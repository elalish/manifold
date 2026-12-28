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

#include "conv.h"
#include "include/manifold/manifoldc.h"
#include "manifold/common.h"
#include "manifold/cross_section.h"
#include "manifold/types.h"

#ifdef __cplusplus
extern "C" {
#endif
ManifoldCrossSection* manifold_cross_section_empty() {
  return to_c(new CrossSection());
}

ManifoldCrossSection* manifold_cross_section_copy(
    const ManifoldCrossSection* cs) {
  auto cross = *from_c(cs);
  return to_c(new CrossSection(cross));
}

ManifoldCrossSection* manifold_cross_section_of_simple_polygon(
    const ManifoldSimplePolygon* p) {
  return to_c(new CrossSection(*from_c(p)));
}

ManifoldCrossSection* manifold_cross_section_of_polygons(
    const ManifoldPolygons* p) {
  return to_c(new CrossSection(*from_c(p)));
}

ManifoldCrossSection* manifold_cross_section_even_odd_simple_polygon(
    const ManifoldSimplePolygon* p) {
  return to_c(new CrossSection(CrossSection::EvenOdd(*from_c(p))));
}

ManifoldCrossSection* manifold_cross_section_even_odd_polygons(
    const ManifoldPolygons* p) {
  return to_c(new CrossSection(CrossSection::EvenOdd(*from_c(p))));
}

ManifoldCrossSection* manifold_cross_section_non_zero_simple_polygon(
    const ManifoldSimplePolygon* p) {
  return to_c(new CrossSection(CrossSection::NonZero(*from_c(p))));
}

ManifoldCrossSection* manifold_cross_section_non_zero_polygons(
    const ManifoldPolygons* p) {
  return to_c(new CrossSection(CrossSection::NonZero(*from_c(p))));
}

ManifoldCrossSectionVec* manifold_cross_section_empty_vec() {
  return to_c(new CrossSectionVec());
}

ManifoldCrossSectionVec* manifold_cross_section_vec(size_t sz) {
  return to_c(new CrossSectionVec(sz));
}

void manifold_cross_section_vec_reserve(ManifoldCrossSectionVec* csv,
                                        size_t sz) {
  from_c(csv)->reserve(sz);
}

size_t manifold_cross_section_vec_length(const ManifoldCrossSectionVec* csv) {
  return from_c(csv)->size();
}

ManifoldCrossSection* manifold_cross_section_vec_get(
    const ManifoldCrossSectionVec* csv, size_t idx) {
  auto cs = (*from_c(csv))[idx];
  return to_c(new CrossSection(cs));
}

void manifold_cross_section_vec_set(ManifoldCrossSectionVec* csv, size_t idx,
                                    const ManifoldCrossSection* cs) {
  (*from_c(csv))[idx] = *from_c(cs);
}

void manifold_cross_section_vec_push_back(ManifoldCrossSectionVec* csv,
                                          const ManifoldCrossSection* cs) {
  return from_c(csv)->push_back(*from_c(cs));
}

ManifoldCrossSection* manifold_cross_section_square(double x, double y,
                                                    int center) {
  auto cs = CrossSection::Square(vec2(x, y), center);
  return to_c(new CrossSection(cs));
}

ManifoldCrossSection* manifold_cross_section_circle(
    double radius, const ManifoldCircularQuality* quality) {
  auto cs = CrossSection::Circle(radius, from_c(quality));
  return to_c(new CrossSection(cs));
}

ManifoldCrossSection* manifold_cross_section_boolean(
    const ManifoldCrossSection* a, const ManifoldCrossSection* b,
    ManifoldOpType op) {
  auto cs = from_c(a)->Boolean(*from_c(b), from_c(op));
  return to_c(new CrossSection(cs));
}

ManifoldCrossSection* manifold_cross_section_batch_boolean(
    const ManifoldCrossSectionVec* csv, ManifoldOpType op) {
  auto cs = CrossSection::BatchBoolean(*from_c(csv), from_c(op));
  return to_c(new CrossSection(cs));
}

ManifoldCrossSection* manifold_cross_section_union(
    const ManifoldCrossSection* a, const ManifoldCrossSection* b) {
  auto cs = (*from_c(a)) + (*from_c(b));
  return to_c(new CrossSection(cs));
}

ManifoldCrossSection* manifold_cross_section_difference(
    const ManifoldCrossSection* a, const ManifoldCrossSection* b) {
  auto cs = (*from_c(a)) - (*from_c(b));
  return to_c(new CrossSection(cs));
}

ManifoldCrossSection* manifold_cross_section_intersection(
    const ManifoldCrossSection* a, const ManifoldCrossSection* b) {
  auto cs = (*from_c(a)) ^ (*from_c(b));
  return to_c(new CrossSection(cs));
}

ManifoldCrossSection* manifold_cross_section_hull(
    const ManifoldCrossSection* cs) {
  auto hulled = from_c(cs)->Hull();
  return to_c(new CrossSection(hulled));
}

ManifoldCrossSection* manifold_cross_section_batch_hull(
    const ManifoldCrossSectionVec* css) {
  auto hulled = CrossSection::Hull(*from_c(css));
  return to_c(new CrossSection(hulled));
}

ManifoldCrossSection* manifold_cross_section_hull_simple_polygon(
    const ManifoldSimplePolygon* ps) {
  auto hulled = CrossSection::Hull(*from_c(ps));
  return to_c(new CrossSection(hulled));
}

ManifoldCrossSection* manifold_cross_section_hull_polygons(
    const ManifoldPolygons* ps) {
  auto hulled = CrossSection::Hull(*from_c(ps));
  return to_c(new CrossSection(hulled));
}

ManifoldCrossSection* manifold_cross_section_translate(
    const ManifoldCrossSection* cs, double x, double y) {
  auto translated = from_c(cs)->Translate(vec2(x, y));
  return to_c(new CrossSection(translated));
}

ManifoldCrossSection* manifold_cross_section_rotate(
    const ManifoldCrossSection* cs, double deg) {
  auto rotated = from_c(cs)->Rotate(deg);
  return to_c(new CrossSection(rotated));
}

ManifoldCrossSection* manifold_cross_section_scale(
    const ManifoldCrossSection* cs, double x, double y) {
  auto scaled = from_c(cs)->Scale(vec2(x, y));
  return to_c(new CrossSection(scaled));
}

ManifoldCrossSection* manifold_cross_section_mirror(
    const ManifoldCrossSection* cs, double ax_x, double ax_y) {
  auto mirrored = from_c(cs)->Mirror(vec2(ax_x, ax_y));
  return to_c(new CrossSection(mirrored));
}

ManifoldCrossSection* manifold_cross_section_transform(
    const ManifoldCrossSection* cs, double x1, double y1, double x2, double y2,
    double x3, double y3) {
  auto mat = mat2x3({x1, y1}, {x2, y2}, {x3, y3});
  auto transformed = from_c(cs)->Transform(mat);
  return to_c(new CrossSection(transformed));
}

ManifoldCrossSection* manifold_cross_section_warp(
    const ManifoldCrossSection* cs, ManifoldVec2 (*fun)(double, double, void*),
    void* ctx) {
  // Bind function with context argument to one without
  using namespace std::placeholders;
  std::function<ManifoldVec2(double, double)> f2 = std::bind(fun, _1, _2, ctx);
  std::function<void(vec2 & v)> warp = [f2](vec2& v) {
    v = from_c(f2(v.x, v.y));
  };
  auto warped = from_c(cs)->Warp(warp);
  return to_c(new CrossSection(warped));
}

ManifoldCrossSection* manifold_cross_section_warp_batch(
    const ManifoldCrossSection* cs,
    void (*fun)(double* xy, size_t count, void* ctx), void* ctx) {
  static_assert(sizeof(vec2) == 2 * sizeof(double));
  auto warped = from_c(cs)->WarpBatch([fun, ctx](VecView<vec2> verts) {
    fun(reinterpret_cast<double*>(verts.data()), verts.size(), ctx);
  });
  return to_c(new CrossSection(warped));
}

ManifoldCrossSection* manifold_cross_section_simplify(
    const ManifoldCrossSection* cs, double tolerance) {
  auto simplified = from_c(cs)->Simplify(tolerance);
  return to_c(new CrossSection(simplified));
}

ManifoldCrossSection* manifold_cross_section_offset(
    const ManifoldCrossSection* cs, double delta, ManifoldJoinType jt,
    double miter_limit, const ManifoldCircularQuality* quality) {
  auto offset =
      from_c(cs)->Offset(delta, from_c(jt), miter_limit, from_c(quality));
  return to_c(new CrossSection(offset));
}

double manifold_cross_section_area(const ManifoldCrossSection* cs) {
  return from_c(cs)->Area();
}

ManifoldVec2 manifold_cross_section_centroid(const ManifoldCrossSection* cs) {
  return to_c(from_c(cs)->Centroid());
}

int manifold_cross_section_winding_number(const ManifoldCrossSection* cs,
                                          double x, double y) {
  return from_c(cs)->WindingNumber({{x, y}})[0];
}

size_t manifold_cross_section_num_vert(const ManifoldCrossSection* cs) {
  return from_c(cs)->NumVert();
}

size_t manifold_cross_section_num_contour(const ManifoldCrossSection* cs) {
  return from_c(cs)->NumContour();
}

int manifold_cross_section_is_empty(const ManifoldCrossSection* cs) {
  return from_c(cs)->IsEmpty();
}

ManifoldRect* manifold_cross_section_bounds(const ManifoldCrossSection* cs) {
  auto rect = from_c(cs)->Bounds();
  return to_c(new Rect(rect));
}

ManifoldPolygons* manifold_cross_section_to_polygons(
    const ManifoldCrossSection* cs) {
  return to_c(new Polygons(from_c(cs)->ToPolygons()));
}

ManifoldCrossSectionVec* manifold_cross_section_decompose(
    const ManifoldCrossSection* cs) {
  return to_c(new CrossSectionVec(from_c(cs)->Decompose()));
}
#ifdef __cplusplus
}
#endif
