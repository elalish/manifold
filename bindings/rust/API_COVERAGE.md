# API Coverage

This document maps every function in the bundled manifold3d C API to its
status in `manifold3d-sys` (raw FFI) and `manifold3d` (safe wrapper).

All C API functions are bound in `manifold3d-sys`. The safe crate wraps the
most commonly needed operations; infrastructure functions (deallocation, vectors,
polygon helpers) are used internally and don't need direct safe wrappers.

**Legend:**
- **Wrapped** - has a safe public method
- **Internal** - used internally by safe wrappers (Drop, helpers)
- **Not wrapped** - bound in sys but no safe wrapper yet

---

## Manifold - Construction

| C API function | Safe wrapper |
|---|---|
| `manifold_cube` | [`Manifold::cube`](crates/manifold3d/src/manifold.rs) |
| `manifold_cylinder` | [`Manifold::cylinder`](crates/manifold3d/src/manifold.rs) |
| `manifold_sphere` | [`Manifold::sphere`](crates/manifold3d/src/manifold.rs) |
| `manifold_tetrahedron` | [`Manifold::tetrahedron`](crates/manifold3d/src/manifold.rs) |
| `manifold_empty` | [`Manifold::empty`](crates/manifold3d/src/manifold.rs) |
| `manifold_of_meshgl` | [`Manifold::from_meshgl`](crates/manifold3d/src/manifold.rs), [`from_mesh_f32`](crates/manifold3d/src/manifold.rs) |
| `manifold_of_meshgl64` | [`Manifold::from_meshgl64`](crates/manifold3d/src/manifold.rs), [`from_mesh_f64`](crates/manifold3d/src/manifold.rs) |
| `manifold_extrude` | [`Manifold::extrude`](crates/manifold3d/src/manifold.rs), [`extrude_with_options`](crates/manifold3d/src/manifold.rs) |
| `manifold_revolve` | [`Manifold::revolve`](crates/manifold3d/src/manifold.rs) |
| `manifold_copy` | [`Clone` impl](crates/manifold3d/src/manifold.rs) |
| `manifold_level_set` | [`Manifold::from_sdf`](crates/manifold3d/src/manifold.rs) |
| `manifold_read_obj` | [`Manifold::from_obj`](crates/manifold3d/src/manifold.rs) |
| `manifold_level_set_seq` | [`Manifold::from_sdf_seq`](crates/manifold3d/src/manifold.rs) |

## Manifold - Boolean Operations

| C API function | Safe wrapper |
|---|---|
| `manifold_union` | [`Manifold::union`](crates/manifold3d/src/manifold.rs), `&a + &b` |
| `manifold_difference` | [`Manifold::difference`](crates/manifold3d/src/manifold.rs), `&a - &b` |
| `manifold_intersection` | [`Manifold::intersection`](crates/manifold3d/src/manifold.rs), `&a ^ &b` |
| `manifold_boolean` | [`Manifold::boolean`](crates/manifold3d/src/manifold.rs) |
| `manifold_batch_boolean` | [`Manifold::batch_boolean`](crates/manifold3d/src/manifold.rs), [`batch_union`](crates/manifold3d/src/manifold.rs), [`batch_difference`](crates/manifold3d/src/manifold.rs) |
| `manifold_batch_hull` | [`Manifold::batch_hull`](crates/manifold3d/src/manifold.rs) |
| `manifold_split` | [`Manifold::split`](crates/manifold3d/src/manifold.rs) |
| `manifold_split_by_plane` | [`Manifold::split_by_plane`](crates/manifold3d/src/manifold.rs) |

## Manifold - Transforms

| C API function | Safe wrapper |
|---|---|
| `manifold_translate` | [`Manifold::translate`](crates/manifold3d/src/manifold.rs) |
| `manifold_rotate` | [`Manifold::rotate`](crates/manifold3d/src/manifold.rs) |
| `manifold_scale` | [`Manifold::scale`](crates/manifold3d/src/manifold.rs) |
| `manifold_transform` | [`Manifold::transform`](crates/manifold3d/src/manifold.rs) |
| `manifold_mirror` | [`Manifold::mirror`](crates/manifold3d/src/manifold.rs) |
| `manifold_warp` | [`Manifold::warp`](crates/manifold3d/src/manifold.rs) |
| `manifold_warp_batch` | [`Manifold::warp_batch`](crates/manifold3d/src/manifold.rs) |
| `manifold_refine` | [`Manifold::refine`](crates/manifold3d/src/manifold.rs) |
| `manifold_refine_to_length` | [`Manifold::refine_to_length`](crates/manifold3d/src/manifold.rs) |
| `manifold_refine_to_tolerance` | [`Manifold::refine_to_tolerance`](crates/manifold3d/src/manifold.rs) |
| `manifold_simplify` | [`Manifold::simplify`](crates/manifold3d/src/manifold.rs) |
| `manifold_remove_degenerates` | [`Manifold::remove_degenerates`](crates/manifold3d/src/manifold.rs) |
| `manifold_smooth_by_normals` | [`Manifold::smooth_by_normals`](crates/manifold3d/src/manifold.rs) |
| `manifold_calculate_normals` | [`Manifold::calculate_normals`](crates/manifold3d/src/manifold.rs) |
| `manifold_calculate_curvature` | [`Manifold::calculate_curvature`](crates/manifold3d/src/manifold.rs) |
| `manifold_set_properties` | [`Manifold::set_properties`](crates/manifold3d/src/manifold.rs) |
| `manifold_trim_by_plane` | [`Manifold::trim_by_plane`](crates/manifold3d/src/manifold.rs) |

## Manifold - Queries

| C API function | Safe wrapper |
|---|---|
| `manifold_is_empty` | [`Manifold::is_empty`](crates/manifold3d/src/manifold.rs) |
| `manifold_volume` | [`Manifold::volume`](crates/manifold3d/src/manifold.rs) |
| `manifold_surface_area` | [`Manifold::surface_area`](crates/manifold3d/src/manifold.rs) |
| `manifold_num_vert` | [`Manifold::num_vert`](crates/manifold3d/src/manifold.rs) |
| `manifold_num_tri` | [`Manifold::num_tri`](crates/manifold3d/src/manifold.rs) |
| `manifold_num_edge` | [`Manifold::num_edge`](crates/manifold3d/src/manifold.rs) |
| `manifold_num_prop` | [`Manifold::num_prop`](crates/manifold3d/src/manifold.rs) |
| `manifold_epsilon` | [`Manifold::epsilon`](crates/manifold3d/src/manifold.rs) |
| `manifold_get_precision` | [`Manifold::precision`](crates/manifold3d/src/manifold.rs) |
| `manifold_with_precision` | [`Manifold::with_precision`](crates/manifold3d/src/manifold.rs) |
| `manifold_num_prop_vert` | [`Manifold::num_prop_vert`](crates/manifold3d/src/manifold.rs) |
| `manifold_genus` | [`Manifold::genus`](crates/manifold3d/src/manifold.rs) |
| `manifold_bounding_box` | [`Manifold::bounding_box`](crates/manifold3d/src/manifold.rs) |
| `manifold_original_id` | [`Manifold::original_id`](crates/manifold3d/src/manifold.rs) |
| `manifold_winding_number` | [`Manifold::winding_number`](crates/manifold3d/src/manifold.rs) |
| `manifold_min_gap` | [`Manifold::min_gap`](crates/manifold3d/src/manifold.rs) |
| `manifold_status` | [`Manifold::status`](crates/manifold3d/src/manifold.rs) |
| `manifold_error_string` | [`CsgError` Display](crates/manifold3d/src/types.rs) |
| `manifold_with_context` | [`Manifold::with_context`](crates/manifold3d/src/manifold.rs) |
| `manifold_as_original` | [`Manifold::as_original`](crates/manifold3d/src/manifold.rs) |

## Manifold - Hull, Decomposition & Mesh Extraction

| C API function | Safe wrapper |
|---|---|
| `manifold_hull` | [`Manifold::hull`](crates/manifold3d/src/manifold.rs) |
| `manifold_hull_pts` | [`Manifold::hull_pts`](crates/manifold3d/src/manifold.rs) |
| `manifold_decompose` | [`Manifold::decompose`](crates/manifold3d/src/manifold.rs) |
| `manifold_slice` | [`Manifold::slice_at_z`](crates/manifold3d/src/manifold.rs), [`slice_to_cross_section`](crates/manifold3d/src/manifold.rs), [`slice_to_cross_section_with_fill_rule`](crates/manifold3d/src/manifold.rs) |
| `manifold_project` | [`Manifold::project`](crates/manifold3d/src/manifold.rs) |
| `manifold_minkowski_sum` | [`Manifold::minkowski_sum`](crates/manifold3d/src/manifold.rs) |
| `manifold_minkowski_difference` | [`Manifold::minkowski_difference`](crates/manifold3d/src/manifold.rs) |
| `manifold_get_meshgl` | [`Manifold::to_meshgl`](crates/manifold3d/src/manifold.rs), [`to_mesh_f32`](crates/manifold3d/src/manifold.rs) |
| `manifold_get_meshgl64` | [`Manifold::to_meshgl64`](crates/manifold3d/src/manifold.rs), [`to_mesh_f64`](crates/manifold3d/src/manifold.rs) |
| `manifold_write_obj` | [`Manifold::to_obj`](crates/manifold3d/src/manifold.rs) |

## Ray Casting

`manifold_ray_cast` returns a new `RayHitVec`. The safe wrapper owns that
vector, copies each hit out into a [`RayHit`](crates/manifold3d/src/ray.rs),
and frees it, so the vector accessors are internal.

| C API function | Safe wrapper |
|---|---|
| `manifold_ray_cast` | [`Manifold::ray_cast`](crates/manifold3d/src/manifold.rs) |
| `manifold_ray_hit_vec_length` | Internal (result copy-out) |
| `manifold_ray_hit_vec_get` | Internal (result copy-out) |

## CrossSection - Construction & Booleans

| C API function | Safe wrapper |
|---|---|
| `manifold_cross_section_empty` | [`CrossSection::empty`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_square` | [`CrossSection::square`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_circle` | [`CrossSection::circle`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_of_polygons` | [`CrossSection::from_polygons`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_even_odd_polygons` | [`CrossSection::from_polygons_with_fill_rule`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_non_zero_polygons` | [`CrossSection::from_polygons_with_fill_rule`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_copy` | [`Clone` impl](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_union` | [`CrossSection::union`](crates/manifold3d/src/cross_section.rs), `&a + &b` |
| `manifold_cross_section_difference` | [`CrossSection::difference`](crates/manifold3d/src/cross_section.rs), `&a - &b` |
| `manifold_cross_section_intersection` | [`CrossSection::intersection`](crates/manifold3d/src/cross_section.rs), `&a ^ &b` |
| `manifold_cross_section_boolean` | [`CrossSection::boolean`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_batch_boolean` | [`CrossSection::batch_boolean`](crates/manifold3d/src/cross_section.rs), [`batch_union`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_batch_hull` | [`CrossSection::batch_hull`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_hull` | [`CrossSection::hull`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_of_simple_polygon` | [`CrossSection::from_simple_polygon`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_even_odd_simple_polygon` | [`CrossSection::from_simple_polygon_with_fill_rule`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_non_zero_simple_polygon` | [`CrossSection::from_simple_polygon_with_fill_rule`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_hull_polygons` | [`CrossSection::hull_polygons`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_hull_simple_polygon` | [`CrossSection::hull_simple_polygon`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_decompose` | [`CrossSection::decompose`](crates/manifold3d/src/cross_section.rs) |

## CrossSection - Transforms & Queries

| C API function | Safe wrapper |
|---|---|
| `manifold_cross_section_translate` | [`CrossSection::translate`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_rotate` | [`CrossSection::rotate`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_scale` | [`CrossSection::scale`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_mirror` | [`CrossSection::mirror`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_offset` | [`CrossSection::offset`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_simplify` | [`CrossSection::simplify`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_warp` | [`CrossSection::warp`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_warp_batch` | [`CrossSection::warp_batch`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_area` | [`CrossSection::area`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_winding_number` | [`CrossSection::winding_number`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_num_vert` | [`CrossSection::num_vert`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_num_contour` | [`CrossSection::num_contour`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_is_empty` | [`CrossSection::is_empty`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_bounds` | [`CrossSection::bounds`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_to_polygons` | [`CrossSection::to_polygons`](crates/manifold3d/src/cross_section.rs) |
| `manifold_cross_section_transform` | [`CrossSection::transform`](crates/manifold3d/src/cross_section.rs) |

## MeshGL (f32) & MeshGL64 (f64)

| C API function | Safe wrapper |
|---|---|
| `manifold_meshgl` | [`MeshGL::new`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_num_vert` | [`MeshGL::num_vert`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_num_tri` | [`MeshGL::num_tri`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_num_prop` | [`MeshGL::num_prop`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_vert_properties` | [`MeshGL::vert_properties`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_tri_verts` | [`MeshGL::tri_verts`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64` | [`MeshGL64::new`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_num_vert` | [`MeshGL64::num_vert`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_num_tri` | [`MeshGL64::num_tri`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_num_prop` | [`MeshGL64::num_prop`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_vert_properties` | [`MeshGL64::vert_properties`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_tri_verts` | [`MeshGL64::tri_verts`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_vert_properties_length` | Internal |
| `manifold_meshgl_tri_length` | Internal |
| `manifold_meshgl64_vert_properties_length` | Internal |
| `manifold_meshgl64_tri_length` | Internal |
| `manifold_meshgl_copy` | Internal (Clone impl) |
| `manifold_meshgl64_copy` | Internal (Clone impl) |
| `manifold_meshgl_w_options` | [`MeshGL::new_with_options`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_w_options` | [`MeshGL64::new_with_options`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_w_tangents` | Not used: `MeshGL::new_with_options` with `halfedge_tangents` covers it |
| `manifold_meshgl64_w_tangents` | Not used: `MeshGL64::new_with_options` with `halfedge_tangents` covers it |
| `manifold_meshgl_halfedge_tangent` | [`MeshGL::halfedge_tangent`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_halfedge_tangent` | [`MeshGL64::halfedge_tangent`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_tangent_length` | Internal |
| `manifold_meshgl64_tangent_length` | Internal |
| `manifold_meshgl_num_run` | [`MeshGL::num_run`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_num_run` | [`MeshGL64::num_run`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_run_flags` | [`MeshGL::run_flags`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_run_flags` | [`MeshGL64::run_flags`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_run_flags_length` | Internal |
| `manifold_meshgl64_run_flags_length` | Internal |
| `manifold_meshgl_backside` | [`MeshGL::backside`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_backside` | [`MeshGL64::backside`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_has_normals` | [`MeshGL::has_normals`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_has_normals` | [`MeshGL64::has_normals`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_merge` | [`MeshGL::merge`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_merge` | [`MeshGL64::merge`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_merge_from_vert` | [`MeshGL::merge_from_vert`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_merge_from_vert` | [`MeshGL64::merge_from_vert`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_merge_to_vert` | [`MeshGL::merge_to_vert`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_merge_to_vert` | [`MeshGL64::merge_to_vert`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_merge_length` | Internal |
| `manifold_meshgl64_merge_length` | Internal |
| `manifold_meshgl_run_index` | [`MeshGL::run_index`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_run_index` | [`MeshGL64::run_index`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_run_index_length` | Internal |
| `manifold_meshgl64_run_index_length` | Internal |
| `manifold_meshgl_run_original_id` | [`MeshGL::run_original_id`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_run_original_id` | [`MeshGL64::run_original_id`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_run_original_id_length` | Internal |
| `manifold_meshgl64_run_original_id_length` | Internal |
| `manifold_meshgl_run_transform` | [`MeshGL::run_transform`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_run_transform` | [`MeshGL64::run_transform`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_run_transform_length` | Internal |
| `manifold_meshgl64_run_transform_length` | Internal |
| `manifold_meshgl_face_id` | [`MeshGL::face_id`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_face_id` | [`MeshGL64::face_id`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl_face_id_length` | Internal |
| `manifold_meshgl64_face_id_length` | Internal |
| `manifold_meshgl64_read_obj` | [`MeshGL64::from_obj`](crates/manifold3d/src/mesh.rs) |
| `manifold_meshgl64_write_obj` | [`MeshGL64::to_obj`](crates/manifold3d/src/mesh.rs) |

## Triangulation

| C API function | Safe wrapper |
|---|---|
| `manifold_triangulate` | [`triangulate_polygons`](crates/manifold3d/src/triangulation.rs) |
| `manifold_triangulation_num_tri` | Internal |
| `manifold_triangulation_tri_verts` | Internal |

## Quality and Globals

Circular quality is per call since manifold 4.0: the circular constructors take
a [`CircularQuality`](crates/manifold3d/src/quality.rs) (or a plain segment
count), and upstream removed the global circular setters. Relative precision is
per manifold too: see [`Manifold::precision`](crates/manifold3d/src/manifold.rs).

| C API function | Safe wrapper |
|---|---|
| `manifold_circular_quality_segments_for` | [`CircularQuality::segments_for`](crates/manifold3d/src/quality.rs) |
| `manifold_circular_quality_for_divisions` | [`CircularQuality::for_divisions`](crates/manifold3d/src/quality.rs) |
| `manifold_reserve_ids` | [`reserve_ids`](crates/manifold3d/src/manifold.rs) |
| `manifold_version` | [`manifold_version`](crates/manifold3d/src/manifold.rs) |

## Box3D Operations (`BoundingBox`)

Fully wrapped via the `BoundingBox` type in `crates/manifold3d/src/bounding_box.rs`.

| C API function | Safe wrapper |
|---|---|
| `manifold_box` | [`BoundingBox::new`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_min` | [`BoundingBox::min`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_max` | [`BoundingBox::max`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_center` | [`BoundingBox::center`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_dimensions` | [`BoundingBox::dimensions`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_scale` | [`BoundingBox::scale`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_is_finite` | [`BoundingBox::is_finite`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_contains_pt` | [`BoundingBox::contains_point`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_contains_box` | [`BoundingBox::contains_box`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_does_overlap_pt` | [`BoundingBox::overlaps_point`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_does_overlap_box` | [`BoundingBox::overlaps_box`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_include_pt` | [`BoundingBox::include_point`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_union` | [`BoundingBox::union`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_transform` | [`BoundingBox::transform`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_translate` | [`BoundingBox::translate`](crates/manifold3d/src/bounding_box.rs) |
| `manifold_box_mul` | [`BoundingBox::mul`](crates/manifold3d/src/bounding_box.rs) |

## Rect2D Operations (`Rect`)

Fully wrapped via the `Rect` type in `crates/manifold3d/src/rect.rs`.

| C API function | Safe wrapper |
|---|---|
| `manifold_rect` | [`Rect::new`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_min` | [`Rect::min`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_max` | [`Rect::max`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_center` | [`Rect::center`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_dimensions` | [`Rect::dimensions`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_scale` | [`Rect::scale`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_is_empty` | [`Rect::is_empty`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_is_finite` | [`Rect::is_finite`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_contains_pt` | [`Rect::contains_point`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_contains_rect` | [`Rect::contains_rect`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_does_overlap_rect` | [`Rect::overlaps_rect`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_include_pt` | [`Rect::include_point`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_union` | [`Rect::union`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_transform` | [`Rect::transform`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_translate` | [`Rect::translate`](crates/manifold3d/src/rect.rs) |
| `manifold_rect_mul` | [`Rect::mul`](crates/manifold3d/src/rect.rs) |

## Polygon Helpers (Internal)

Used internally by `CrossSection::from_polygons`, `slice_at_z`, `triangulate_polygons`, etc.

| C API function |
|---|---|
| `manifold_polygons` | Internal |
| `manifold_polygons_length` | Internal |
| `manifold_polygons_simple_length` | Internal |
| `manifold_polygons_get_point` | Internal |
| `manifold_polygons_get_simple` | Not used |
| `manifold_simple_polygon` | Internal |
| `manifold_simple_polygon_get_point` | Not used |
| `manifold_simple_polygon_length` | Not used |

## Vector Containers (Internal)

Used internally by batch operations, decompose, etc.

| C API function |
|---|---|
| `manifold_manifold_vec` | Internal |
| `manifold_manifold_empty_vec` | Internal |
| `manifold_manifold_vec_get` | Internal |
| `manifold_manifold_vec_length` | Internal |
| `manifold_manifold_vec_push_back` | Internal |
| `manifold_manifold_vec_reserve` | Not used |
| `manifold_manifold_vec_set` | Not used |
| `manifold_cross_section_vec` | Internal |
| `manifold_cross_section_empty_vec` | Internal |
| `manifold_cross_section_vec_get` | Internal |
| `manifold_cross_section_vec_length` | Internal |
| `manifold_cross_section_vec_push_back` | Internal |
| `manifold_cross_section_vec_reserve` | Not used |
| `manifold_cross_section_vec_set` | Not used |

## Execution Context (cancellation + progress)

| C API function | Safe wrapper |
|---|---|
| `manifold_execution_context` | [`ExecutionContext::new`](crates/manifold3d/src/execution.rs) |
| `manifold_execution_context_cancel` | [`ExecutionContext::cancel`](crates/manifold3d/src/execution.rs) |
| `manifold_execution_context_cancelled` | [`ExecutionContext::is_cancelled`](crates/manifold3d/src/execution.rs) |
| `manifold_execution_context_progress` | [`ExecutionContext::progress`](crates/manifold3d/src/execution.rs) |
| `manifold_execution_context_level_set` | [`Manifold::from_sdf_with_context`](crates/manifold3d/src/manifold.rs) |
| `manifold_execution_context_level_set_seq` | [`Manifold::from_sdf_seq_with_context`](crates/manifold3d/src/manifold.rs) |
| `manifold_execution_context_of_meshgl` | [`Manifold::from_meshgl_with_context`](crates/manifold3d/src/manifold.rs) |
| `manifold_execution_context_of_meshgl64` | [`Manifold::from_meshgl64_with_context`](crates/manifold3d/src/manifold.rs) |

## Deallocation (Internal)

Every C function that returns a handle (`T*`) allocates it, and the caller
frees it with the matching `manifold_delete_*`. The safe wrappers do that in
their `Drop` implementations. Functions returning `const T*` lend a pointer
into an object's own storage instead, which the safe wrappers copy out.

| Function group | Count |
|---|---|
| `manifold_delete_*` | 13 |

---

## Summary

Counts are one row per C function in the tables above. The total must equal the
number of `pub fn manifold_*` declarations in `manifold3d-sys/src/lib.rs`;
if it doesn't, a function was bound without being documented here.

A row counts as **Wrapped** when its status cell links a safe method,
**Internal** when the cell starts with `Internal`, and **Bound, unused**
otherwise (`Not used`, `Not wrapped`).

| Category | Wrapped | Internal | Bound, unused |
|---|---|---|---|
| Manifold construction | 13 | 0 | 0 |
| Manifold booleans | 8 | 0 | 0 |
| Manifold transforms | 17 | 0 | 0 |
| Manifold queries | 20 | 0 | 0 |
| Manifold hull/decompose/mesh | 10 | 0 | 0 |
| Ray casting | 1 | 2 | 0 |
| CrossSection construction & booleans | 20 | 0 | 0 |
| CrossSection transforms & queries | 16 | 0 | 0 |
| MeshGL/MeshGL64 | 40 | 20 | 2 |
| Triangulation | 1 | 2 | 0 |
| Quality and globals | 4 | 0 | 0 |
| Box3D (BoundingBox) | 16 | 0 | 0 |
| Rect2D (Rect) | 16 | 0 | 0 |
| Polygon helpers | 0 | 5 | 3 |
| Vector containers | 0 | 10 | 4 |
| ExecutionContext (cancel/progress + factories) | 8 | 0 | 0 |
| Delete | 0 | 13 | 0 |
| **Total** | **190** | **52** | **9** |

190 + 52 + 9 = 251, matching the sys crate's 251 declarations.

"Bound, unused" means the function is declared in `manifold3d-sys` but the
safe crate never calls it: vector and polygon operations with no safe-API
consumer, and the two `*_w_tangents` constructors, which `new_with_options`
covers. They stay bound so callers working at the sys level have the whole C
API available.

`types.h` also has two `static inline` helpers, `manifold_meshgl_options_init`
and `manifold_meshgl64_options_init`, with no symbol to bind. The sys crate
has `const fn` versions of them under the same names. The coverage check only
reads `manifoldc.h`, so it does not count them.

All operations commonly needed for CSG workflows have safe wrappers.
