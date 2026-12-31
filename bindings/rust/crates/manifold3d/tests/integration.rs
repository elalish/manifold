use approx::assert_relative_eq;
use manifold3d::{
    BoundingBox, CircularQuality, CrossSection, FillRule, JoinType, Manifold, MeshGL, MeshGL64,
    MeshGL64Options, MeshGLOptions, OpType, Rect, reserve_ids, triangulate_polygons,
};

// ── Primitive tests ─────────────────────────────────────────────────────

#[test]
fn cube_volume() {
    let c = Manifold::cube(2.0, 3.0, 4.0, true);
    assert_relative_eq!(c.volume(), 24.0, epsilon = 0.01);
}

#[test]
fn cube_not_empty() {
    let c = Manifold::cube(1.0, 1.0, 1.0, true);
    assert!(!c.is_empty());
}

#[test]
fn empty_is_empty() {
    let e = Manifold::empty();
    assert!(e.is_empty());
}

#[test]
fn sphere_volume() {
    let r = 10.0;
    let s = Manifold::sphere(r, 64);
    let expected = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
    assert_relative_eq!(s.volume(), expected, epsilon = expected * 0.02);
}

#[test]
fn cylinder_volume() {
    let r = 10.0;
    let h = 20.0;
    let c = Manifold::cylinder(h, r, r, 64, false);
    let expected = std::f64::consts::PI * r * r * h;
    assert_relative_eq!(c.volume(), expected, epsilon = expected * 0.02);
}

#[test]
fn frustum_cylinder_volume() {
    let (r_low, r_high) = (5.0, 2.0);
    let h = 10.0;
    let c = Manifold::cylinder(h, r_low, r_high, 64, false);
    let expected =
        std::f64::consts::PI * h * (r_low * r_low + r_low * r_high + r_high * r_high) / 3.0;
    assert_relative_eq!(c.volume(), expected, epsilon = expected * 0.02);
    // The volume is the same with the radii swapped, so check the taper.
    let low = c.slice_to_cross_section(0.25 * h).area();
    let high = c.slice_to_cross_section(0.75 * h).area();
    assert!(low > high, "{low} <= {high}");
}

// ── Boolean operation tests ─────────────────────────────────────────────

#[test]
fn difference_reduces_volume() {
    let big = Manifold::cube(10.0, 10.0, 10.0, true);
    let small = Manifold::cube(4.0, 4.0, 4.0, true);
    let result = &big - &small;
    assert_relative_eq!(result.volume(), 936.0, epsilon = 1.0);
}

#[test]
fn union_of_same_object() {
    let a = Manifold::cube(5.0, 5.0, 5.0, true);
    let b = Manifold::cube(5.0, 5.0, 5.0, true);
    let result = &a + &b;
    assert_relative_eq!(result.volume(), 125.0, epsilon = 1.0);
}

#[test]
fn intersection_of_overlapping_cubes() {
    let a = Manifold::cube(10.0, 10.0, 10.0, true);
    let b = Manifold::cube(10.0, 10.0, 10.0, true).translate(3.0, 0.0, 0.0);
    let result = &a ^ &b;
    assert_relative_eq!(result.volume(), 700.0, epsilon = 5.0);
}

#[test]
fn difference_with_non_overlapping_is_noop() {
    let a = Manifold::cube(2.0, 2.0, 2.0, true);
    let b = Manifold::cube(2.0, 2.0, 2.0, true).translate(100.0, 0.0, 0.0);
    let result = &a - &b;
    assert_relative_eq!(result.volume(), 8.0, epsilon = 0.1);
}

#[test]
fn subtract_cylinder_from_cube() {
    let cube = Manifold::cube(20.0, 20.0, 20.0, true);
    let hole = Manifold::cylinder(30.0, 5.0, 5.0, 32, false).translate(0.0, 0.0, -15.0);
    let result = &cube - &hole;
    let expected = 8000.0 - std::f64::consts::PI * 25.0 * 20.0;
    assert_relative_eq!(result.volume(), expected, epsilon = expected * 0.05);
}

// ── Transform tests ─────────────────────────────────────────────────────

#[test]
fn translate_preserves_volume() {
    let c = Manifold::cube(2.0, 3.0, 4.0, true);
    let moved = c.translate(100.0, 200.0, 300.0);
    assert_relative_eq!(moved.volume(), 24.0, epsilon = 0.01);
}

#[test]
fn scale_changes_volume() {
    let c = Manifold::cube(1.0, 1.0, 1.0, true);
    let scaled = c.scale(2.0, 3.0, 4.0);
    assert_relative_eq!(scaled.volume(), 24.0, epsilon = 0.01);
}

#[test]
fn transform_identity_preserves_volume() {
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    #[rustfmt::skip]
    let identity = [
        1.0, 0.0, 0.0,  // col1: X basis
        0.0, 1.0, 0.0,  // col2: Y basis
        0.0, 0.0, 1.0,  // col3: Z basis
        0.0, 0.0, 0.0,  // col4: translation
    ];
    let result = cube.transform(&identity);
    assert_relative_eq!(result.volume(), 24.0, epsilon = 0.01);
}

#[test]
fn transform_with_rotation() {
    // 90 degree rotation about Z axis should preserve volume.
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    #[rustfmt::skip]
    let rot_z_90 = [
        0.0,  1.0, 0.0,  // col1
       -1.0,  0.0, 0.0,  // col2
        0.0,  0.0, 1.0,  // col3
        0.0,  0.0, 0.0,  // col4
    ];
    let result = cube.transform(&rot_z_90);
    assert_relative_eq!(result.volume(), 24.0, epsilon = 0.01);
}

#[test]
fn transform_with_translation() {
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    #[rustfmt::skip]
    let m = [
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        100.0, 200.0, 300.0,
    ];
    let result = cube.transform(&m);
    assert_relative_eq!(result.volume(), 24.0, epsilon = 0.01);
    let bb = result.bounding_box().unwrap();
    let bb_min = bb.min();
    assert_relative_eq!(bb_min[0], 99.0, epsilon = 0.1);
    assert_relative_eq!(bb_min[1], 198.5, epsilon = 0.1);
}

// ── Mesh round-trip tests ───────────────────────────────────────────────

#[test]
fn mesh_f64_round_trip() {
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    assert_relative_eq!(cube.volume(), 24.0, epsilon = 0.1);

    let (verts, n_props, indices) = cube.to_mesh_f64();
    assert!(n_props >= 3);
    assert!(!verts.is_empty());
    assert!(!indices.is_empty());

    let rebuilt = Manifold::from_mesh_f64(&verts, n_props, &indices).unwrap();
    assert_relative_eq!(rebuilt.volume(), 24.0, epsilon = 0.5);
}

#[test]
fn mesh_f32_round_trip() {
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let rebuilt = Manifold::from_mesh_f32(&verts, n_props, &indices).unwrap();
    assert_relative_eq!(rebuilt.volume(), 24.0, epsilon = 0.5);
}

#[test]
fn to_meshgl_returns_full_mesh_container() {
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);

    let mesh32 = cube.to_meshgl();
    let (verts32, n_props32, indices32) = cube.to_mesh_f32();
    assert_eq!(mesh32.vert_properties(), verts32);
    assert_eq!(mesh32.num_prop(), n_props32);
    assert_eq!(mesh32.tri_verts(), indices32);

    let mesh64 = cube.to_meshgl64();
    let (verts64, n_props64, indices64) = cube.to_mesh_f64();
    assert_eq!(mesh64.vert_properties(), verts64);
    assert_eq!(mesh64.num_prop(), n_props64);
    assert_eq!(mesh64.tri_verts(), indices64);
}

#[test]
fn csg_result_round_trip() {
    let big = Manifold::cube(10.0, 10.0, 10.0, true);
    let small = Manifold::cube(4.0, 4.0, 4.0, true);
    let result = &big - &small;
    let (verts, n_props, indices) = result.to_mesh_f64();
    let rebuilt = Manifold::from_mesh_f64(&verts, n_props, &indices).unwrap();
    assert_relative_eq!(rebuilt.volume(), 936.0, epsilon = 5.0);
}

#[test]
fn empty_mesh_returns_empty_manifold() {
    let result = Manifold::from_mesh_f64(&[], 3, &[]);
    let manifold = result.expect("empty mesh should be valid");
    assert!(manifold.is_empty());
    assert!(manifold.status().is_ok());
}

#[test]
fn default_values_are_empty() {
    assert!(Manifold::default().is_empty());
    assert!(CrossSection::default().is_empty());
}

// ── Chained operations ──────────────────────────────────────────────────

#[test]
fn chained_booleans_work() {
    let base = Manifold::cube(20.0, 20.0, 20.0, true);
    let hole1 = Manifold::cylinder(30.0, 3.0, 3.0, 32, false).translate(0.0, 0.0, -15.0);
    let hole2 = Manifold::cylinder(30.0, 3.0, 3.0, 32, false).translate(5.0, 0.0, -15.0);
    let result = &(&base - &hole1) - &hole2;
    let vol = result.volume();
    assert!(vol < 8000.0, "volume {vol} should be < 8000");
    assert!(vol > 6000.0, "volume {vol} should be > 6000");
}

#[test]
fn five_chained_subtractions() {
    let mut result = Manifold::cube(30.0, 30.0, 30.0, true);
    for i in 0..5 {
        let hole = Manifold::sphere(2.0, 16).translate(f64::from(i) * 5.0 - 10.0, 0.0, 0.0);
        result = &result - &hole;
    }
    assert!(result.volume() > 0.0);
    assert!(result.volume() < 27000.0);
}

// ── Split by plane tests ────────────────────────────────────────────────

#[test]
fn split_by_plane_halves_cube() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let (pos, neg) = cube.split_by_plane([1.0, 0.0, 0.0], 0.0);
    assert_relative_eq!(pos.volume(), 500.0, epsilon = 5.0);
    assert_relative_eq!(neg.volume(), 500.0, epsilon = 5.0);
}

#[test]
fn split_by_plane_off_center() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let (pos, neg) = cube.split_by_plane([1.0, 0.0, 0.0], 2.0);
    assert_relative_eq!(pos.volume(), 300.0, epsilon = 10.0);
    assert_relative_eq!(neg.volume(), 700.0, epsilon = 10.0);
}

#[test]
fn split_by_plane_z_axis() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let (pos, neg) = cube.split_by_plane([0.0, 0.0, 1.0], 0.0);
    assert_relative_eq!(pos.volume(), 500.0, epsilon = 5.0);
    assert_relative_eq!(neg.volume(), 500.0, epsilon = 5.0);
}

// ── Trim by plane tests ────────────────────────────────────────────────

#[test]
fn trim_by_plane_keeps_positive_half() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let trimmed = cube.trim_by_plane([1.0, 0.0, 0.0], 0.0);
    assert_relative_eq!(trimmed.volume(), 500.0, epsilon = 5.0);
}

#[test]
fn trim_by_plane_z_removes_top() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let trimmed = cube.trim_by_plane([0.0, 0.0, -1.0], 0.0);
    assert_relative_eq!(trimmed.volume(), 500.0, epsilon = 5.0);
}

// ── Batch boolean tests ─────────────────────────────────────────────────

#[test]
fn batch_union_multiple_cubes() {
    let cubes: Vec<Manifold> = (0..5)
        .map(|i| Manifold::cube(2.0, 2.0, 2.0, true).translate(f64::from(i) * 10.0, 0.0, 0.0))
        .collect();
    let result = Manifold::batch_union(&cubes);
    assert_relative_eq!(result.volume(), 40.0, epsilon = 1.0);
}

#[test]
fn batch_difference_drills_holes() {
    let base = Manifold::cube(30.0, 30.0, 30.0, true);
    let hole = Manifold::sphere(2.0, 16);
    let mut parts = vec![base];
    for i in 0..3 {
        parts.push(hole.translate(f64::from(i) * 8.0 - 8.0, 0.0, 0.0));
    }
    let result = Manifold::batch_difference(&parts);
    assert!(result.volume() < 27000.0);
    assert!(result.volume() > 26000.0);
}

#[test]
fn batch_union_empty_input() {
    let result = Manifold::batch_union(&[]);
    assert!(result.is_empty());
}

// ── Slice at Z tests ────────────────────────────────────────────────────

#[test]
fn slice_cube_at_midpoint() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let contours = cube.slice_at_z(0.0);
    assert_eq!(contours.len(), 1);
    assert!(contours[0].len() >= 4);
}

#[test]
fn slice_outside_returns_empty() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let contours = cube.slice_at_z(100.0);
    assert!(contours.is_empty());
}

// ── Decompose tests ─────────────────────────────────────────────────────

#[test]
fn decompose_single_body() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let parts = cube.decompose();
    assert_eq!(parts.len(), 1);
    assert_relative_eq!(parts[0].volume(), 1000.0, epsilon = 1.0);
}

#[test]
fn decompose_two_bodies() {
    let a = Manifold::cube(5.0, 5.0, 5.0, true).translate(-10.0, 0.0, 0.0);
    let b = Manifold::cube(5.0, 5.0, 5.0, true).translate(10.0, 0.0, 0.0);
    let combined = &a + &b;
    let parts = combined.decompose();
    assert_eq!(parts.len(), 2);
}

// ── Triangulate tests ───────────────────────────────────────────────────

#[test]
fn triangulate_simple_square() {
    let square = vec![vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]];
    let tris = triangulate_polygons(&square, 1e-6);
    assert!(tris.is_some());
    assert_eq!(tris.unwrap().len(), 2);
}

#[test]
fn triangulate_l_shape() {
    let l_shape = vec![vec![
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 5.0],
        [5.0, 5.0],
        [5.0, 10.0],
        [0.0, 10.0],
    ]];
    let tris = triangulate_polygons(&l_shape, 1e-6);
    assert!(tris.is_some());
    assert_eq!(tris.unwrap().len(), 4);
}

#[test]
fn triangulate_empty_returns_none() {
    let result = triangulate_polygons(&[], 1e-6);
    assert!(result.is_none());
}

// ── CrossSection tests ──────────────────────────────────────────────────

#[test]
fn cross_section_empty_is_empty() {
    let cs = CrossSection::empty();
    assert!(cs.is_empty());
    assert_relative_eq!(cs.area(), 0.0, epsilon = 1e-6);
}

#[test]
fn cross_section_square_area() {
    let cs = CrossSection::square(10.0, 5.0, true);
    assert!(!cs.is_empty());
    assert_relative_eq!(cs.area(), 50.0, epsilon = 0.1);
}

#[test]
fn cross_section_circle_area() {
    let r = 10.0;
    let cs = CrossSection::circle(r, 64);
    let expected = std::f64::consts::PI * r * r;
    assert_relative_eq!(cs.area(), expected, epsilon = expected * 0.02);
}

#[test]
fn cross_section_centroid() {
    let cs = CrossSection::square(1.0, 2.0, false);
    assert_eq!(cs.centroid(), Some([0.5, 1.0]));
    assert_eq!(CrossSection::default().centroid(), None);
}

#[test]
fn cross_section_winding_number() {
    // A 10x10 square with a centered 4x4 hole.
    let cs =
        CrossSection::square(10.0, 10.0, true).difference(&CrossSection::square(4.0, 4.0, true));
    assert_eq!(cs.winding_number(4.0, 0.0), 1);
    assert_eq!(cs.winding_number(0.0, 0.0), 0, "inside the hole");
    assert_eq!(cs.winding_number(20.0, 0.0), 0, "outside");
    assert_eq!(cs.winding_number(f64::NAN, 0.0), 0);
    assert_eq!(CrossSection::default().winding_number(0.0, 0.0), 0);
}

#[test]
fn cross_section_from_polygons() {
    let square = vec![vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]];
    let cs = CrossSection::from_polygons(&square);
    assert!(!cs.is_empty());
    assert_relative_eq!(cs.area(), 100.0, epsilon = 1.0);
}

#[test]
fn cross_section_union() {
    let a = CrossSection::square(10.0, 10.0, true);
    let b = CrossSection::square(10.0, 10.0, true).translate(5.0, 0.0);
    let result = &a + &b;
    assert_relative_eq!(result.area(), 150.0, epsilon = 1.0);
}

#[test]
fn cross_section_difference() {
    let a = CrossSection::square(10.0, 10.0, true);
    let b = CrossSection::square(4.0, 4.0, true);
    let result = &a - &b;
    assert_relative_eq!(result.area(), 84.0, epsilon = 1.0);
}

#[test]
fn cross_section_intersection() {
    let a = CrossSection::square(10.0, 10.0, true);
    let b = CrossSection::square(10.0, 10.0, true).translate(3.0, 0.0);
    let result = &a ^ &b;
    assert_relative_eq!(result.area(), 70.0, epsilon = 1.0);
}

#[test]
fn cross_section_offset_grow() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let grown = cs.offset(1.0, JoinType::Square, 2.0, 0);
    assert_relative_eq!(grown.area(), 144.0, epsilon = 2.0);
}

#[test]
fn cross_section_offset_shrink() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let shrunk = cs.offset(-1.0, JoinType::Square, 2.0, 0);
    assert_relative_eq!(shrunk.area(), 64.0, epsilon = 2.0);
}

#[test]
fn cross_section_offset_round() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let grown = cs.offset(2.0, JoinType::Round, 2.0, 32);
    assert!(grown.area() > 185.0, "got {}", grown.area());
    assert!(grown.area() < 250.0, "got {}", grown.area());
}

#[test]
fn cross_section_bounds() {
    let cs = CrossSection::square(10.0, 6.0, false);
    let r = cs.bounds();
    let lo = r.min();
    let hi = r.max();
    assert_relative_eq!(lo[0], 0.0, epsilon = 0.1);
    assert_relative_eq!(lo[1], 0.0, epsilon = 0.1);
    assert_relative_eq!(hi[0], 10.0, epsilon = 0.1);
    assert_relative_eq!(hi[1], 6.0, epsilon = 0.1);
}

#[test]
fn cross_section_to_polygons_roundtrip() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let polys = cs.to_polygons();
    assert!(!polys.is_empty());
    let cs2 = CrossSection::from_polygons(&polys);
    assert_relative_eq!(cs2.area(), cs.area(), epsilon = 0.1);
}

#[test]
fn cross_section_translate() {
    let cs = CrossSection::square(4.0, 4.0, false);
    let moved = cs.translate(10.0, 20.0);
    let r = moved.bounds();
    let lo = r.min();
    assert_relative_eq!(lo[0], 10.0, epsilon = 0.1);
    assert_relative_eq!(lo[1], 20.0, epsilon = 0.1);
}

#[test]
fn cross_section_scale() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let scaled = cs.scale(2.0, 3.0);
    assert_relative_eq!(scaled.area(), 600.0, epsilon = 1.0);
}

#[test]
fn cross_section_clone() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let cloned = cs.clone();
    assert_relative_eq!(cloned.area(), cs.area(), epsilon = 0.01);
}

#[test]
fn cross_section_hull() {
    let l_shape = vec![vec![
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 5.0],
        [5.0, 5.0],
        [5.0, 10.0],
        [0.0, 10.0],
    ]];
    let cs = CrossSection::from_polygons(&l_shape);
    let hull = cs.hull();
    assert!(hull.area() >= cs.area() - 0.1);
    assert!(hull.area() <= 100.5);
}

// ── Extrude tests ───────────────────────────────────────────────────────

#[test]
fn extrude_square_to_cube() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let solid = Manifold::extrude(&cs, 10.0);
    assert_relative_eq!(solid.volume(), 1000.0, epsilon = 5.0);
}

#[test]
fn extrude_circle_to_cylinder() {
    let r = 5.0;
    let h = 20.0;
    let cs = CrossSection::circle(r, 64);
    let solid = Manifold::extrude(&cs, h);
    let expected = std::f64::consts::PI * r * r * h;
    assert_relative_eq!(solid.volume(), expected, epsilon = expected * 0.02);
}

#[test]
fn slice_to_cross_section_roundtrip() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let cs = cube.slice_to_cross_section(0.0);
    assert!(!cs.is_empty());
    assert_relative_eq!(cs.area(), 100.0, epsilon = 1.0);

    let solid = Manifold::extrude(&cs, 10.0);
    assert_relative_eq!(solid.volume(), 1000.0, epsilon = 5.0);
}

#[test]
fn slice_to_cross_section_with_fill_rule() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);

    // A cube slice is a single, positively-oriented contour, so Positive
    // (the default) and NonZero agree on it; the explicit variant should
    // reproduce the default's result.
    let default_cs = cube.slice_to_cross_section(0.0);
    let positive = cube.slice_to_cross_section_with_fill_rule(0.0, FillRule::Positive);
    let non_zero = cube.slice_to_cross_section_with_fill_rule(0.0, FillRule::NonZero);

    let even_odd = cube.slice_to_cross_section_with_fill_rule(0.0, FillRule::EvenOdd);

    assert_relative_eq!(positive.area(), default_cs.area(), epsilon = 1.0);
    assert_relative_eq!(non_zero.area(), 100.0, epsilon = 1.0);
    assert_relative_eq!(even_odd.area(), 100.0, epsilon = 1.0);
}

#[test]
fn slice_offset_extrude_pipeline() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let cs = cube.slice_to_cross_section(0.0);
    let grown = cs.offset(2.0, JoinType::Square, 2.0, 0);
    let solid = Manifold::extrude(&grown, 10.0);
    assert_relative_eq!(solid.volume(), 1960.0, epsilon = 100.0);
}

#[test]
fn extrude_empty_cross_section() {
    let cs = CrossSection::empty();
    let solid = Manifold::extrude(&cs, 10.0);
    assert!(solid.is_empty());
}

// ── Send safety test ────────────────────────────────────────────────────

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn manifold_is_send() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let handle = std::thread::spawn(move || cube.volume());
    let vol = handle.join().unwrap();
    assert_relative_eq!(vol, 1000.0, epsilon = 1.0);
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn cross_section_is_send() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let handle = std::thread::spawn(move || cs.area());
    let area = handle.join().unwrap();
    assert_relative_eq!(area, 100.0, epsilon = 1.0);
}

// ── f64 precision test ──────────────────────────────────────────────────

#[test]
fn f64_precision_at_large_coordinates() {
    // A 1e-5 cube at 1000: f32 spacing there is about 6e-5, so the feature
    // only survives through MeshGL64. Built shapes start at float precision,
    // which would also merge it, hence with_precision first.
    let side = 1e-5;
    let tiny = Manifold::cube(side, side, side, false)
        .with_precision(Manifold::MIN_RELATIVE_PRECISION)
        .translate(1000.0, 1000.0, 1000.0);
    assert_relative_eq!(
        tiny.volume(),
        side.powi(3),
        epsilon = 0.0,
        max_relative = 1e-3
    );

    let (verts, n_props, indices) = tiny.to_mesh_f64();
    let rebuilt = Manifold::from_mesh_f64(&verts, n_props, &indices).unwrap();
    assert_relative_eq!(
        rebuilt.volume(),
        side.powi(3),
        epsilon = 0.0,
        max_relative = 1e-3
    );

    // The same mesh through f32 loses the feature, so the test tells the
    // two paths apart.
    let (verts32, n_props32, _) = tiny.to_mesh_f32();
    let xs: Vec<f32> = verts32.chunks(n_props32).map(|v| v[0]).collect();
    let spread =
        xs.iter().copied().fold(f32::MIN, f32::max) - xs.iter().copied().fold(f32::MAX, f32::min);
    assert!(
        (f64::from(spread) - side).abs() > side / 2.0,
        "f32 kept the feature, spread {spread}"
    );
}

// ── Bounding box tests ──────────────────────────────────────────────────

#[test]
fn bounding_box_cube() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let bb = cube.bounding_box().unwrap();
    let min = bb.min();
    let max = bb.max();
    assert_relative_eq!(min[0], -5.0, epsilon = 0.1);
    assert_relative_eq!(max[0], 5.0, epsilon = 0.1);
}

#[test]
fn bounding_box_empty_is_none() {
    let e = Manifold::empty();
    assert!(e.bounding_box().is_none());
}

// ── Clone test ──────────────────────────────────────────────────────────

#[test]
fn manifold_clone() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let cloned = cube.clone();
    assert_relative_eq!(cloned.volume(), 1000.0, epsilon = 1.0);
    // Original should still work after clone.
    assert_relative_eq!(cube.volume(), 1000.0, epsilon = 1.0);
}

// ── MeshGL types tests ──────────────────────────────────────────────────

#[test]
fn meshgl_basic() {
    use manifold3d::MeshGL;
    // A single triangle.
    let verts: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u32> = vec![0, 1, 2];
    let mesh = MeshGL::new(&verts, 3, &indices).expect("valid MeshGL");
    assert_eq!(mesh.num_vert(), 3);
    assert_eq!(mesh.num_tri(), 1);
    assert_eq!(mesh.num_prop(), 3);
}

#[test]
fn meshgl64_basic() {
    use manifold3d::MeshGL64;
    let verts: Vec<f64> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u64> = vec![0, 1, 2];
    let mesh = MeshGL64::new(&verts, 3, &indices).expect("valid MeshGL64");
    assert_eq!(mesh.num_vert(), 3);
    assert_eq!(mesh.num_tri(), 1);
    assert_eq!(mesh.num_prop(), 3);
}

#[test]
fn meshgl_empty_is_valid() {
    let mesh = MeshGL::new(&[], 3, &[]).expect("empty MeshGL should be valid");
    assert_eq!(mesh.num_vert(), 0);
    assert_eq!(mesh.num_tri(), 0);
    assert_eq!(mesh.num_prop(), 3);
    assert!(mesh.vert_properties().is_empty());
    assert!(mesh.tri_verts().is_empty());

    let mesh64 = MeshGL64::new(&[], 3, &[]).expect("empty MeshGL64 should be valid");
    assert_eq!(mesh64.num_vert(), 0);
    assert_eq!(mesh64.num_tri(), 0);
    assert_eq!(mesh64.num_prop(), 3);
    assert!(mesh64.vert_properties().is_empty());
    assert!(mesh64.tri_verts().is_empty());
}

#[test]
fn meshgl_invalid_shapes_return_error() {
    assert!(MeshGL::new(&[], 2, &[]).is_err());
    assert!(MeshGL::new(&[0.0, 0.0], 3, &[]).is_err());
    assert!(MeshGL::new(&[], 3, &[0, 1]).is_err());
    assert!(
        MeshGL::new_with_options(&[], 3, &[], MeshGLOptions::new().halfedge_tangents(&[0.0]))
            .is_err()
    );

    assert!(MeshGL64::new(&[], 2, &[]).is_err());
    assert!(MeshGL64::new(&[0.0, 0.0], 3, &[]).is_err());
    assert!(MeshGL64::new(&[], 3, &[0, 1]).is_err());
    assert!(
        MeshGL64::new_with_options(
            &[],
            3,
            &[],
            MeshGL64Options::new().halfedge_tangents(&[0.0])
        )
        .is_err()
    );
}

#[test]
fn meshgl_new_with_options_preserves_metadata() {
    let verts: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u32> = vec![0, 1, 2];
    let run_indices = vec![0, 3];
    let run_original_ids = vec![42];
    let merge_from = vec![1];
    let merge_to = vec![2];
    let tangents = vec![0.0f32; 12];

    let mesh = MeshGL::new_with_options(
        &verts,
        3,
        &indices,
        MeshGLOptions::new()
            .runs(&run_indices, &run_original_ids)
            .merge_vertices(&merge_from, &merge_to)
            .halfedge_tangents(&tangents),
    )
    .expect("valid MeshGL options");

    assert_eq!(mesh.run_index(), run_indices);
    assert_eq!(mesh.run_original_id(), run_original_ids);
    assert_eq!(mesh.merge_from_vert(), merge_from);
    assert_eq!(mesh.merge_to_vert(), merge_to);
    assert_eq!(mesh.halfedge_tangent().len(), tangents.len());
}

#[test]
fn meshgl64_new_with_options_preserves_metadata() {
    let verts: Vec<f64> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u64> = vec![0, 1, 2];
    let run_indices = vec![0, 3];
    let run_original_ids = vec![43];
    let merge_from = vec![1];
    let merge_to = vec![2];
    let tangents = vec![0.0f64; 12];

    let mesh = MeshGL64::new_with_options(
        &verts,
        3,
        &indices,
        MeshGL64Options::new()
            .runs(&run_indices, &run_original_ids)
            .merge_vertices(&merge_from, &merge_to)
            .halfedge_tangents(&tangents),
    )
    .expect("valid MeshGL64 options");

    assert_eq!(mesh.run_index(), run_indices);
    assert_eq!(mesh.run_original_id(), run_original_ids);
    assert_eq!(mesh.merge_from_vert(), merge_from);
    assert_eq!(mesh.merge_to_vert(), merge_to);
    assert_eq!(mesh.halfedge_tangent().len(), tangents.len());
}

#[test]
fn meshgl_options_invalid_metadata_returns_error() {
    let verts: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u32> = vec![0, 1, 2];

    assert!(
        MeshGL::new_with_options(&verts, 3, &indices, MeshGLOptions::new().runs(&[0], &[]))
            .is_err()
    );
    assert!(
        MeshGL::new_with_options(&verts, 3, &indices, MeshGLOptions::new().runs(&[1], &[1]))
            .is_err()
    );
    assert!(
        MeshGL::new_with_options(
            &verts,
            3,
            &[0, 1, 2, 0, 2, 1],
            MeshGLOptions::new().runs(&[0, 3], &[1])
        )
        .is_err()
    );
    assert!(
        MeshGL::new_with_options(
            &verts,
            3,
            &indices,
            MeshGLOptions::new().merge_vertices(&[1, 2], &[1])
        )
        .is_err()
    );
    assert!(
        MeshGL64::new_with_options(
            &[0.0f64, 0.0, 0.0],
            3,
            &[0, 0, 0],
            MeshGL64Options::new().halfedge_tangents(&[0.0])
        )
        .is_err()
    );
}

#[test]
fn manifold_from_meshgl_with_options() {
    let cube = Manifold::cube(2.0, 2.0, 2.0, true);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let mesh = MeshGL::new_with_options(
        &verts,
        n_props,
        &indices,
        MeshGLOptions::new().runs(&[0], &[reserve_ids(1)]),
    )
    .expect("valid MeshGL options");

    let rebuilt = Manifold::from_meshgl(&mesh).expect("MeshGL should produce a manifold");
    assert_relative_eq!(rebuilt.volume(), cube.volume(), epsilon = 0.01);
}

#[test]
fn manifold_from_meshgl64_with_options() {
    let cube = Manifold::cube(2.0, 2.0, 2.0, true);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh = MeshGL64::new_with_options(
        &verts,
        n_props,
        &indices,
        MeshGL64Options::new().runs(&[0], &[reserve_ids(1)]),
    )
    .expect("valid MeshGL64 options");

    let rebuilt = Manifold::from_meshgl64(&mesh).expect("MeshGL64 should produce a manifold");
    assert_relative_eq!(rebuilt.volume(), cube.volume(), epsilon = 0.01);
}

// ── Hull tests ──────────────────────────────────────────────────────

#[test]
fn manifold_hull() {
    // Hull of a cube is the cube itself (already convex).
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let hull = cube.hull();
    assert_relative_eq!(hull.volume(), 1000.0, epsilon = 5.0);
}

#[test]
fn hull_from_points() {
    let points = vec![
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
    ];
    let hull = Manifold::hull_pts(&points);
    assert!(!hull.is_empty());
    assert!(hull.volume() > 0.0);
}

// ── Mirror test ─────────────────────────────────────────────────────

#[test]
fn mirror_preserves_volume() {
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    let mirrored = cube.mirror([1.0, 0.0, 0.0]);
    assert_relative_eq!(mirrored.volume(), 24.0, epsilon = 0.01);
}

// ── Refine test ─────────────────────────────────────────────────────

#[test]
fn refine_increases_mesh_density() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let original_verts = cube.num_vert();
    let refined = cube.refine(2);
    assert!(refined.num_vert() > original_verts);
    assert_relative_eq!(refined.volume(), 1000.0, epsilon = 5.0);
}

// ── Tetrahedron test ────────────────────────────────────────────────

#[test]
fn tetrahedron_has_volume() {
    let tet = Manifold::tetrahedron();
    assert!(!tet.is_empty());
    assert!(tet.volume() > 0.0);
    assert_eq!(tet.num_vert(), 4);
    assert_eq!(tet.num_tri(), 4);
}

// ── Revolve test ────────────────────────────────────────────────────

#[test]
fn revolve_circle_makes_torus_like() {
    // Revolve a small circle offset from the Y axis to make a torus-like shape.
    let cs = CrossSection::circle(2.0, 32).translate(5.0, 0.0);
    let solid = Manifold::revolve(&cs, 32, 360.0);
    assert!(!solid.is_empty());
    assert!(solid.volume() > 0.0);
}

#[test]
fn revolve_angle_rules() {
    // Upstream master: a negative angle revolves the other way (same
    // volume), a zero angle is invalid input, and a partial sweep is a
    // proportional share of the full one.
    let cs = CrossSection::square(2.0, 2.0, false).translate(4.0, 0.0);
    let full = Manifold::revolve(&cs, 64, 360.0);
    let quarter = Manifold::revolve(&cs, 64, 90.0);
    let back = Manifold::revolve(&cs, 64, -90.0);
    assert!(quarter.status().is_ok() && back.status().is_ok());
    assert_relative_eq!(quarter.volume(), back.volume(), max_relative = 1e-9);
    assert_relative_eq!(quarter.volume(), full.volume() / 4.0, max_relative = 0.02);
    assert!(Manifold::revolve(&cs, 64, 0.0).status().is_err());
}

// ── Query tests ─────────────────────────────────────────────────────

#[test]
fn genus_of_sphere_is_zero() {
    let s = Manifold::sphere(10.0, 32);
    assert_eq!(s.genus(), 0);
}

#[test]
fn num_edge_positive() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    assert!(cube.num_edge() > 0);
}

#[test]
fn epsilon_positive() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    assert!(cube.epsilon() >= 0.0);
}

// ── Split test ──────────────────────────────────────────────────────

#[test]
fn split_by_manifold() {
    let big = Manifold::cube(10.0, 10.0, 10.0, true);
    let cutter = Manifold::cube(10.0, 10.0, 10.0, true).translate(5.0, 0.0, 0.0);
    let (inside, outside) = big.split(&cutter);
    assert!(!inside.is_empty());
    assert!(!outside.is_empty());
}

// ── Project test ────────────────────────────────────────────────────

#[test]
fn project_cube_to_2d() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let polys = cube.project();
    assert!(!polys.is_empty());
}

// ── CrossSection simplify test ──────────────────────────────────────

#[test]
fn cross_section_simplify() {
    let cs = CrossSection::circle(10.0, 128);
    let simplified = cs.simplify(0.5);
    assert!(simplified.num_vert() <= cs.num_vert());
    assert_relative_eq!(simplified.area(), cs.area(), epsilon = 10.0);
}

// ── CrossSection batch tests ────────────────────────────────────────

#[test]
fn cross_section_batch_union() {
    let sections: Vec<CrossSection> = (0..3)
        .map(|i| CrossSection::square(5.0, 5.0, true).translate(f64::from(i) * 10.0, 0.0))
        .collect();
    let result = CrossSection::batch_union(&sections);
    assert!(!result.is_empty());
    assert!(result.area() > 25.0);
}

// ── Smooth out test ─────────────────────────────────────────────────

// ── Min gap test ────────────────────────────────────────────────────

#[test]
fn min_gap_between_separated_cubes() {
    let a = Manifold::cube(4.0, 4.0, 4.0, true).translate(-5.0, 0.0, 0.0);
    let b = Manifold::cube(4.0, 4.0, 4.0, true).translate(5.0, 0.0, 0.0);
    let gap = a.min_gap(&b, 20.0);
    // Cubes are 4x4x4 centered at x=-5 and x=5: edges at x=-3 and x=3, gap=6.
    assert_relative_eq!(gap, 6.0, epsilon = 0.5);
}

// ── Spatial query tests ────────────────────────────────────────────

#[test]
fn nearest_point_preserves_input_order() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    let hits = cube.nearest_point(&[[3.0, 0.25, 0.75], [0.125, 0.5, 0.5]]);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].position, [1.0, 0.25, 0.75]);
    assert_eq!(hits[1].crossing, -1);
}

#[test]
fn ray_cast_through_cube() {
    // Cube from [0,0,0] to [10,10,10].
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    // Ray along +X through the center of the cube.
    let hits = cube.ray_cast([-5.0, 5.0, 5.0], [15.0, 5.0, 5.0]);
    // Should hit two faces (entry and exit).
    assert_eq!(hits.len(), 2);
    // Entry hit near x=0, exit hit near x=10.
    let mut distances: Vec<f64> = hits.iter().map(|h| h.position[0]).collect();
    distances.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_relative_eq!(distances[0], 0.0, epsilon = 0.1);
    assert_relative_eq!(distances[1], 10.0, epsilon = 0.1);
    // crossing is +1 where the ray enters the solid and -1 where it leaves.
    let mut by_x: Vec<_> = hits.iter().collect();
    by_x.sort_by(|a, b| a.position[0].partial_cmp(&b.position[0]).unwrap());
    assert_eq!(by_x[0].crossing, 1);
    assert_eq!(by_x[1].crossing, -1);
}

#[test]
fn ray_cast_miss() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    // Ray that misses entirely.
    let hits = cube.ray_cast([100.0, 100.0, 100.0], [200.0, 200.0, 200.0]);
    assert!(hits.is_empty());
}

#[test]
fn ray_cast_hit_has_normal() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let hits = cube.ray_cast([-5.0, 5.0, 5.0], [15.0, 5.0, 5.0]);
    assert!(!hits.is_empty());
    for hit in &hits {
        // Normal should be unit length.
        let len = (hit.normal[0].powi(2) + hit.normal[1].powi(2) + hit.normal[2].powi(2)).sqrt();
        assert_relative_eq!(len, 1.0, epsilon = 0.01);
    }
}

// ── Minkowski tests ─────────────────────────────────────────────────

#[test]
fn minkowski_sum_increases_volume() {
    let a = Manifold::cube(4.0, 4.0, 4.0, true);
    let b = Manifold::sphere(1.0, 16);
    let result = a.minkowski_sum(&b);
    assert!(result.volume() > a.volume());
}

#[test]
fn minkowski_difference_produces_result() {
    let a = Manifold::cube(10.0, 10.0, 10.0, true);
    let b = Manifold::sphere(1.0, 16);
    let result = a.minkowski_difference(&b);
    assert!(!result.is_empty());
    assert!(result.volume() < a.volume());
}

#[test]
fn sweep_of_a_cross_section_closes_a_loop() {
    // The section stands on the circle, and faces along it.
    let path: Vec<[f64; 12]> = (0..=12)
        .map(|i| {
            let (y, x) = (f64::from(i) * std::f64::consts::PI / 6.0).sin_cos();
            let mut pose = [0.0; 12];
            (pose[0], pose[1], pose[5]) = (x, y, 1.0);
            (pose[9], pose[10]) = (3.0 * x, 3.0 * y);
            pose
        })
        .collect();
    let ring = CrossSection::square(1.0, 1.0, true).sweep(&path);
    assert_eq!(ring.genus(), 1);
    assert!((ring.volume() - 18.0).abs() < 1e-9);
}

#[test]
fn sweep_sections_changes_the_outlines() {
    let square = |x: f64, s: f64| vec![[x, 0.0], [x + s, 0.0], [x + s, s], [x, s]];
    let at = |z| [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, z];
    let (together, apart) = (
        [square(0.0, 1.0), square(1.0, 1.0)],
        [square(-2.0, 1.0), square(3.0, 1.0)],
    );
    // One part becomes two.
    let fork = Manifold::sweep_sections(&[
        (&together, at(0.0)),
        (&together, at(1.0)),
        (&apart, at(3.0)),
    ]);
    assert!((fork.volume() - 6.0).abs() < 1e-9);
    assert_eq!(fork.genus(), 0);
    assert_eq!(fork.decompose().len(), 1);
    let wrong = [(&together[..], at(0.0)), (&apart[..1], at(1.0))];
    assert!(Manifold::sweep_sections(&wrong).status().is_err());
    assert!(Manifold::sweep_sections(&[]).is_empty());
}

#[test]
fn sweep_joins_the_poses_of_a_path() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    let at = |x, y, x_scale| [x_scale, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, y, 0.0];
    let path = [at(0.0, 0.0, 1.0), at(3.0, 0.0, 1.0), at(3.0, 2.0, 1.0)];
    assert!((cube.sweep(&path).volume() - 6.0).abs() < 1e-9);
    assert!(cube.sweep(&[]).is_empty());
    // A mirrored pose has no way to it.
    assert!(cube.sweep(&[at(0.0, 0.0, -1.0)]).status().is_err());
}

#[test]
fn sweep_warp_gives_each_vertex_its_own_way() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    // The top moves, but the bottom stays.
    let sweep = cube.sweep_warp(2, |x, y, z, time| [x + 2.0 * z * time, y, z]);
    assert!((sweep.volume() - 2.0).abs() < 1e-9);
    assert!(cube.sweep_warp(0, |x, y, z, _| [x, y, z]).status().is_err());
}

#[test]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn sweep_warp_callback_panic_resumes_after_ffi() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    let result = std::panic::catch_unwind(|| {
        let _ = cube.sweep_warp(2, |_, _, _, _| panic!("sweep panic"));
    });
    assert_panic_message(result, "sweep panic");
}

#[test]
fn remove_overlaps_after_a_warp() {
    // Drags one corner of a cube through the opposite one.
    let poked = Manifold::cube(1.0, 1.0, 1.0, true).warp(|x, y, z| {
        if x > 0.0 && y > 0.0 && z > 0.0 {
            [-1.0; 3]
        } else {
            [x, y, z]
        }
    });
    assert!((poked.remove_overlaps().volume() - 0.25).abs() < 1e-9);
}

// ── Extrude with options test ───────────────────────────────────────

#[test]
fn extrude_with_twist() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let solid = Manifold::extrude_with_options(&cs, 20.0, 10, 90.0, 1.0, 1.0);
    assert!(!solid.is_empty());
    // Twisted extrusion preserves cross-sectional area, so volume is similar.
    assert!(solid.volume() > 1000.0);
}

// ── Calculate normals/curvature tests ───────────────────────────────

#[test]
fn calculate_normals_adds_properties() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let with_normals = cube.calculate_normals(60.0);
    assert!(!with_normals.is_empty());
    assert_eq!(with_normals.num_prop(), 3);
    assert_eq!(with_normals.to_meshgl64().num_prop(), 6);
}

#[test]
fn calculate_curvature_adds_properties() {
    let sphere = Manifold::sphere(10.0, 32);
    let with_curvature = sphere.calculate_curvature(3, 4);
    assert!(!with_curvature.is_empty());
    assert!(with_curvature.num_prop() >= 5);
}

// ── Refine variants tests ───────────────────────────────────────────

#[test]
fn refine_to_length_increases_density() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let original_verts = cube.num_vert();
    let refined = cube.refine_to_length(2.0);
    assert!(refined.num_vert() > original_verts);
    assert_relative_eq!(refined.volume(), 1000.0, epsilon = 5.0);
}

#[test]
fn refine_to_tolerance_increases_density() {
    // Use a coarse sphere so there's room to refine.
    let sphere = Manifold::sphere(10.0, 8);
    let original_verts = sphere.num_vert();
    let refined = sphere.refine_to_tolerance(0.1);
    assert!(refined.num_vert() >= original_verts);
}

// ── Smooth by normals test ──────────────────────────────────────────

#[test]
fn smooth_by_normals_works() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let with_normals = cube.calculate_normals(60.0);
    let smoothed = with_normals.smooth_by_normals();
    assert!(!smoothed.is_empty());
}

// ── Additional query tests ──────────────────────────────────────────

#[test]
fn num_prop_on_constructed_manifold() {
    // Primitive manifolds may not have a fixed num_prop until mesh extraction.
    // Build from mesh data where we control n_props.
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    // calculate_normals writes the first three properties after position.
    let with_normals = cube.calculate_normals(60.0);
    assert_eq!(with_normals.num_prop(), 3);
}

// ── Batch difference test ───────────────────────────────────────────

#[test]
fn batch_difference_specific() {
    let base = Manifold::cube(20.0, 20.0, 20.0, true);
    let hole = Manifold::cylinder(30.0, 3.0, 3.0, 32, false).translate(0.0, 0.0, -15.0);
    let parts = vec![base, hole];
    let result = Manifold::batch_difference(&parts);
    assert!(result.volume() < 8000.0);
    assert!(result.volume() > 7000.0);
}

// ── JoinType::Bevel test ────────────────────────────────────────────

#[test]
fn cross_section_offset_bevel() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let grown = cs.offset(1.0, JoinType::Bevel, 2.0, 0);
    // Beveled corners cut off corners, area should be between square offset (144) and no offset (100).
    assert!(grown.area() > 100.0);
    assert!(grown.area() < 150.0);
}

// ── CrossSection::extrude convenience ───────────────────────────────

#[test]
fn cross_section_extrude_convenience() {
    let cs = CrossSection::square(10.0, 10.0, true);
    let solid = cs.extrude(5.0);
    assert_relative_eq!(solid.volume(), 500.0, epsilon = 5.0);
}

// ── Warp tests ──────────────────────────────────────────────────────

#[test]
fn manifold_warp_translates() {
    let cube = Manifold::cube(4.0, 4.0, 4.0, true);
    // Warp: shift everything +10 in X.
    let warped = cube.warp(|x, y, z| [x + 10.0, y, z]);
    assert_relative_eq!(warped.volume(), 64.0, epsilon = 1.0);
    let bb = warped.bounding_box().unwrap();
    let min = bb.min();
    assert!(min[0] > 7.0, "min x should be shifted: got {}", min[0]);
}

#[test]
fn cross_section_warp_scales() {
    let cs = CrossSection::square(10.0, 10.0, true);
    // Warp: double X coordinates.
    let warped = cs.warp(|x, y| [x * 2.0, y]);
    // Area should roughly double (20x10 = 200).
    assert!(warped.area() > 150.0);
}

// ── Set properties test ─────────────────────────────────────────────

#[test]
fn set_properties_adds_custom_data() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    // Add a 4th property: distance from origin.
    // Note: old_props may be empty for primitive manifolds, so use pos directly.
    let with_props = cube.set_properties(4, |new, pos, _old| {
        new[0] = pos[0];
        new[1] = pos[1];
        new[2] = pos[2];
        new[3] = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
    });
    assert!(!with_props.is_empty());
    assert_eq!(with_props.num_prop(), 4);
}

// ── SDF (level set) test ────────────────────────────────────────────

#[test]
fn from_sdf_creates_manifold() {
    // SDF for a sphere of radius 5 centered at origin.
    let result = Manifold::from_sdf(
        |x, y, z| 5.0 - (x * x + y * y + z * z).sqrt(),
        ([-6.0, -6.0, -6.0], [6.0, 6.0, 6.0]),
        1.0,
        0.0,
        0.05,
    );
    assert!(!result.is_empty());
    // Positive is inside, so this is the ball, not the box around it.
    let ball = 4.0 / 3.0 * std::f64::consts::PI * 125.0;
    assert_relative_eq!(result.volume(), ball, max_relative = 0.05);
    // SDF meshing produces a solid — verify it has vertices and faces.
    assert!(result.num_vert() > 10);
    assert!(result.num_tri() > 10);
}

// ── OBJ I/O tests ───────────────────────────────────────────────────

#[test]
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn obj_round_trip() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let obj_str = cube.to_obj();
    assert!(!obj_str.is_empty());
    assert!(obj_str.contains("v "), "OBJ should contain vertex lines");

    let rebuilt = Manifold::from_obj(&obj_str).unwrap();
    assert!(!rebuilt.is_empty());
    assert_relative_eq!(rebuilt.volume(), 1000.0, epsilon = 50.0);
}

#[test]
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn from_obj_invalid_returns_error() {
    let result = Manifold::from_obj("not valid obj data");
    // Either parses as empty or returns error — both are acceptable.
    if let Ok(m) = result {
        assert!(m.is_empty());
    }
}

// ── Rotate test ─────────────────────────────────────────────────────

#[test]
fn rotate_preserves_volume() {
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    let rotated = cube.rotate(45.0, 0.0, 0.0);
    assert_relative_eq!(rotated.volume(), 24.0, epsilon = 0.1);
}

// ── Surface area test ───────────────────────────────────────────────

#[test]
fn cube_surface_area() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    // Surface area of 10x10x10 cube = 6 * 100 = 600.
    assert_relative_eq!(cube.surface_area(), 600.0, epsilon = 1.0);
}

// ── Centroid test ───────────────────────────────────────────────────

#[test]
fn cube_centroid() {
    let cube = Manifold::cube(1.0, 2.0, 3.0, false);
    assert_eq!(cube.centroid(), Some([0.5, 1.0, 1.5]));
    assert_eq!(cube.difference(&cube).centroid(), None);
}

// ── nalgebra convenience tests ──────────────────────────────────────
// Run with: cargo test --features nalgebra

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_transform() {
    use nalgebra::{Matrix3, Vector3};
    let cube = Manifold::cube(2.0, 3.0, 4.0, true);
    let identity = Matrix3::identity();
    let translation = Vector3::new(100.0, 200.0, 300.0);
    let result = cube.transform_nalgebra(&identity, &translation);
    assert_relative_eq!(result.volume(), 24.0, epsilon = 0.01);
    let (bb_min, _) = result.bounding_box_nalgebra().unwrap();
    assert_relative_eq!(bb_min.x, 99.0, epsilon = 0.1);
}

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_vertices_round_trip() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let (verts, faces) = cube.to_vertices_and_faces();
    assert!(!verts.is_empty());
    assert!(!faces.is_empty());
    let rebuilt = Manifold::from_vertices_and_faces(&verts, &faces).unwrap();
    assert_relative_eq!(rebuilt.volume(), 1000.0, epsilon = 5.0);
}

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_split_by_plane() {
    use nalgebra::Vector3;
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let normal = Vector3::new(1.0, 0.0, 0.0);
    let (pos, neg) = cube.split_by_plane_nalgebra(&normal, 0.0);
    assert_relative_eq!(pos.volume(), 500.0, epsilon = 5.0);
    assert_relative_eq!(neg.volume(), 500.0, epsilon = 5.0);
}

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_trim_by_plane() {
    use nalgebra::Vector3;
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let normal = Vector3::new(0.0, 0.0, -1.0);
    let trimmed = cube.trim_by_plane_nalgebra(&normal, 0.0);
    assert_relative_eq!(trimmed.volume(), 500.0, epsilon = 5.0);
}

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_mirror() {
    use nalgebra::Vector3;
    // A cube offset along x, mirrored through the yz plane, lands on the
    // other side with its volume intact.
    let cube = Manifold::cube(2.0, 2.0, 2.0, true).translate(5.0, 0.0, 0.0);
    let normal = Vector3::new(1.0, 0.0, 0.0);
    let mirrored = cube.mirror_nalgebra(&normal);
    assert_relative_eq!(mirrored.volume(), 8.0, epsilon = 0.01);
    let (bb_min, bb_max) = mirrored.bounding_box_nalgebra().unwrap();
    assert_relative_eq!(bb_min.x, -6.0, epsilon = 0.01);
    assert_relative_eq!(bb_max.x, -4.0, epsilon = 0.01);
}

// ── BoundingBox tests ──────────────────────────────────────────────────

#[test]
fn bounding_box_new_and_accessors() {
    let bb = BoundingBox::new([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]);
    assert_eq!(bb.min(), [1.0, 2.0, 3.0]);
    assert_eq!(bb.max(), [4.0, 5.0, 6.0]);
    assert_relative_eq!(bb.dimensions()[0], 3.0, epsilon = 1e-10);
    assert_relative_eq!(bb.dimensions()[1], 3.0, epsilon = 1e-10);
    assert_relative_eq!(bb.dimensions()[2], 3.0, epsilon = 1e-10);
    assert_relative_eq!(bb.center()[0], 2.5, epsilon = 1e-10);
    assert_relative_eq!(bb.center()[1], 3.5, epsilon = 1e-10);
    assert_relative_eq!(bb.center()[2], 4.5, epsilon = 1e-10);
    assert!(bb.scale() > 0.0);
    assert!(bb.is_finite());
    assert!(!bb.is_empty());
}

#[test]
fn bounding_box_contains_point() {
    let bb = BoundingBox::new([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    assert!(bb.contains_point([5.0, 5.0, 5.0]));
    assert!(!bb.contains_point([15.0, 5.0, 5.0]));
    assert!(!bb.contains_point([-1.0, 5.0, 5.0]));
}

#[test]
fn bounding_box_contains_box() {
    let outer = BoundingBox::new([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let inner = BoundingBox::new([2.0, 2.0, 2.0], [8.0, 8.0, 8.0]);
    let outside = BoundingBox::new([20.0, 20.0, 20.0], [30.0, 30.0, 30.0]);
    assert!(outer.contains_box(&inner));
    assert!(!inner.contains_box(&outer));
    assert!(!outer.contains_box(&outside));
}

#[test]
fn bounding_box_overlaps() {
    let a = BoundingBox::new([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = BoundingBox::new([5.0, 5.0, 5.0], [15.0, 15.0, 15.0]);
    let c = BoundingBox::new([20.0, 20.0, 20.0], [30.0, 30.0, 30.0]);
    assert!(a.overlaps_box(&b));
    assert!(b.overlaps_box(&a));
    assert!(!a.overlaps_box(&c));
    assert!(a.overlaps_point([5.0, 5.0, 5.0]));
    assert!(!a.overlaps_point([15.0, 5.0, 5.0]));
}

#[test]
fn bounding_box_include_point() {
    let mut bb = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    bb.include_point([5.0, 5.0, 5.0]);
    assert_relative_eq!(bb.max()[0], 5.0, epsilon = 1e-10);
    assert_relative_eq!(bb.max()[1], 5.0, epsilon = 1e-10);
}

#[test]
fn bounding_box_union() {
    let a = BoundingBox::new([0.0, 0.0, 0.0], [5.0, 5.0, 5.0]);
    let b = BoundingBox::new([3.0, 3.0, 3.0], [10.0, 10.0, 10.0]);
    let u = a.union(&b);
    assert_relative_eq!(u.min()[0], 0.0, epsilon = 1e-10);
    assert_relative_eq!(u.max()[0], 10.0, epsilon = 1e-10);
}

#[test]
fn bounding_box_translate() {
    let bb = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let moved = bb.translate([10.0, 20.0, 30.0]);
    assert_relative_eq!(moved.min()[0], 10.0, epsilon = 1e-10);
    assert_relative_eq!(moved.min()[1], 20.0, epsilon = 1e-10);
    assert_relative_eq!(moved.min()[2], 30.0, epsilon = 1e-10);
}

#[test]
fn bounding_box_mul() {
    let bb = BoundingBox::new([1.0, 1.0, 1.0], [2.0, 2.0, 2.0]);
    let scaled = bb.mul([3.0, 3.0, 3.0]);
    assert_relative_eq!(scaled.min()[0], 3.0, epsilon = 1e-10);
    assert_relative_eq!(scaled.max()[0], 6.0, epsilon = 1e-10);
}

#[test]
fn bounding_box_transform_identity() {
    let bb = BoundingBox::new([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]);
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let result = bb.transform(&identity);
    assert_relative_eq!(result.min()[0], 1.0, epsilon = 1e-10);
    assert_relative_eq!(result.max()[2], 6.0, epsilon = 1e-10);
}

#[test]
fn bounding_box_clone_is_independent() {
    let bb = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let clone = bb.clone();
    // Modifying the original via include_point shouldn't affect the clone.
    drop(bb);
    assert_relative_eq!(clone.max()[0], 1.0, epsilon = 1e-10);
}

#[test]
fn bounding_box_is_empty() {
    let empty = BoundingBox::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    assert!(empty.is_empty());
    let nonempty = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    assert!(!nonempty.is_empty());
}

// ── Rect tests ─────────────────────────────────────────────────────────

#[test]
fn rect_new_and_accessors() {
    let r = Rect::new([1.0, 2.0], [4.0, 6.0]);
    assert_eq!(r.min(), [1.0, 2.0]);
    assert_eq!(r.max(), [4.0, 6.0]);
    assert_relative_eq!(r.dimensions()[0], 3.0, epsilon = 1e-10);
    assert_relative_eq!(r.dimensions()[1], 4.0, epsilon = 1e-10);
    assert_relative_eq!(r.center()[0], 2.5, epsilon = 1e-10);
    assert_relative_eq!(r.center()[1], 4.0, epsilon = 1e-10);
    assert!(r.scale() > 0.0);
    assert!(r.is_finite());
    assert!(!r.is_empty());
}

#[test]
fn rect_contains_point() {
    let r = Rect::new([0.0, 0.0], [10.0, 10.0]);
    assert!(r.contains_point([5.0, 5.0]));
    assert!(!r.contains_point([15.0, 5.0]));
    assert!(!r.contains_point([-1.0, 5.0]));
}

#[test]
fn rect_contains_rect() {
    let outer = Rect::new([0.0, 0.0], [10.0, 10.0]);
    let inner = Rect::new([2.0, 2.0], [8.0, 8.0]);
    assert!(outer.contains_rect(&inner));
    assert!(!inner.contains_rect(&outer));
}

#[test]
fn rect_overlaps() {
    let a = Rect::new([0.0, 0.0], [10.0, 10.0]);
    let b = Rect::new([5.0, 5.0], [15.0, 15.0]);
    let c = Rect::new([20.0, 20.0], [30.0, 30.0]);
    assert!(a.overlaps_rect(&b));
    assert!(!a.overlaps_rect(&c));
}

#[test]
fn rect_include_point() {
    let mut r = Rect::new([0.0, 0.0], [1.0, 1.0]);
    r.include_point([5.0, 5.0]);
    assert_relative_eq!(r.max()[0], 5.0, epsilon = 1e-10);
    assert_relative_eq!(r.max()[1], 5.0, epsilon = 1e-10);
}

#[test]
fn rect_union() {
    let a = Rect::new([0.0, 0.0], [5.0, 5.0]);
    let b = Rect::new([3.0, 3.0], [10.0, 10.0]);
    let u = a.union(&b);
    assert_relative_eq!(u.min()[0], 0.0, epsilon = 1e-10);
    assert_relative_eq!(u.max()[0], 10.0, epsilon = 1e-10);
}

#[test]
fn rect_translate() {
    let r = Rect::new([0.0, 0.0], [1.0, 1.0]);
    let moved = r.translate([10.0, 20.0]);
    assert_relative_eq!(moved.min()[0], 10.0, epsilon = 1e-10);
    assert_relative_eq!(moved.min()[1], 20.0, epsilon = 1e-10);
}

#[test]
fn rect_mul() {
    let r = Rect::new([1.0, 1.0], [2.0, 2.0]);
    let scaled = r.mul([3.0, 3.0]);
    assert_relative_eq!(scaled.min()[0], 3.0, epsilon = 1e-10);
    assert_relative_eq!(scaled.max()[0], 6.0, epsilon = 1e-10);
}

#[test]
fn rect_clone_is_independent() {
    let r = Rect::new([0.0, 0.0], [1.0, 1.0]);
    let clone = r.clone();
    drop(r);
    assert_relative_eq!(clone.max()[0], 1.0, epsilon = 1e-10);
}

#[test]
fn rect_is_empty() {
    let empty = Rect::new([0.0, 0.0], [0.0, 0.0]);
    assert!(empty.is_empty());
    let nonempty = Rect::new([0.0, 0.0], [1.0, 1.0]);
    assert!(!nonempty.is_empty());
}

// ── FillRule tests ─────────────────────────────────────────────────────

#[test]
fn fill_rule_positive_default() {
    // A clockwise square distinguishes Positive from EvenOdd: Positive treats
    // it as outside, while EvenOdd still fills it.
    let clockwise_square = vec![vec![[0.0, 0.0], [0.0, 10.0], [10.0, 10.0], [10.0, 0.0]]];
    let default_cs = CrossSection::from_polygons(&clockwise_square);
    let positive_cs =
        CrossSection::from_polygons_with_fill_rule(&clockwise_square, FillRule::Positive);
    let even_odd_cs =
        CrossSection::from_polygons_with_fill_rule(&clockwise_square, FillRule::EvenOdd);
    assert_relative_eq!(default_cs.area(), positive_cs.area(), epsilon = 0.1);
    assert!((default_cs.area() - even_odd_cs.area()).abs() > 1.0);
}

#[test]
fn fill_rule_non_zero() {
    // A self-intersecting polygon (figure-8 shape) should produce different
    // results with EvenOdd vs NonZero fill rules.
    let figure_8 = vec![vec![[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]]];
    let even_odd = CrossSection::from_polygons_with_fill_rule(&figure_8, FillRule::EvenOdd);
    let non_zero = CrossSection::from_polygons_with_fill_rule(&figure_8, FillRule::NonZero);
    // Both should produce valid (non-empty) cross-sections.
    assert!(!even_odd.is_empty() || !non_zero.is_empty());
}

#[test]
fn fill_rule_reads_winding() {
    // A clockwise square has winding -1 inside. Positive drops it, NonZero
    // and EvenOdd keep it, which also proves the rule is threaded through
    // to a different C constructor rather than ignored.
    let cw = vec![vec![[0.0, 0.0], [0.0, 10.0], [10.0, 10.0], [10.0, 0.0]]];
    let positive = CrossSection::from_polygons_with_fill_rule(&cw, FillRule::Positive);
    let non_zero = CrossSection::from_polygons_with_fill_rule(&cw, FillRule::NonZero);
    let even_odd = CrossSection::from_polygons_with_fill_rule(&cw, FillRule::EvenOdd);
    assert!(positive.is_empty());
    assert_relative_eq!(non_zero.area(), 100.0, epsilon = 0.1);
    assert_relative_eq!(even_odd.area(), 100.0, epsilon = 0.1);

    // Upstream dropped the Negative rule. Reversing the contours and using
    // Positive gives the same result.
    let reversed: Vec<Vec<[f64; 2]>> = cw
        .iter()
        .map(|ring| ring.iter().rev().copied().collect())
        .collect();
    let as_negative = CrossSection::from_polygons_with_fill_rule(&reversed, FillRule::Positive);
    assert_relative_eq!(as_negative.area(), 100.0, epsilon = 0.1);

    // Same for a single contour.
    let simple_positive =
        CrossSection::from_simple_polygon_with_fill_rule(&cw[0], FillRule::Positive);
    let simple_non_zero =
        CrossSection::from_simple_polygon_with_fill_rule(&cw[0], FillRule::NonZero);
    assert!(simple_positive.is_empty());
    assert_relative_eq!(simple_non_zero.area(), 100.0, epsilon = 0.1);
}

// ── CrossSection::transform tests ──────────────────────────────────────

#[test]
fn cross_section_transform_identity() {
    let cs = CrossSection::square(10.0, 10.0, false);
    let identity = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]; // 2D identity
    let result = cs.transform(&identity);
    assert_relative_eq!(result.area(), cs.area(), epsilon = 0.1);
}

#[test]
fn cross_section_transform_translate() {
    let cs = CrossSection::square(4.0, 4.0, false);
    // Translation by (10, 20) via 3x2 matrix
    let m = [1.0, 0.0, 0.0, 1.0, 10.0, 20.0];
    let moved = cs.transform(&m);
    let r = moved.bounds();
    assert_relative_eq!(r.min()[0], 10.0, epsilon = 0.1);
    assert_relative_eq!(r.min()[1], 20.0, epsilon = 0.1);
}

// ── CrossSection::decompose tests ──────────────────────────────────────

#[test]
fn cross_section_decompose_single() {
    let cs = CrossSection::square(10.0, 10.0, false);
    let parts = cs.decompose();
    assert_eq!(parts.len(), 1);
    assert_relative_eq!(parts[0].area(), cs.area(), epsilon = 0.1);
}

#[test]
fn cross_section_decompose_two_disjoint() {
    let a = CrossSection::square(5.0, 5.0, false);
    let b = CrossSection::square(5.0, 5.0, false).translate(20.0, 0.0);
    let both = CrossSection::batch_union(&[a, b]);
    let parts = both.decompose();
    assert_eq!(parts.len(), 2);
}

// ── Manifold::as_original tests ────────────────────────────────────────

#[test]
fn as_original_assigns_unique_id() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let orig = cube.as_original(-1);
    let id = orig.original_id();
    // as_original should assign a non-negative ID.
    assert!(id >= 0, "expected non-negative id, got {id}");
}

#[test]
fn as_original_preserves_geometry() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let orig = cube.as_original(-1);
    assert_relative_eq!(orig.volume(), cube.volume(), epsilon = 0.01);
    assert_eq!(orig.num_vert(), cube.num_vert());
}

// ── MeshGL/MeshGL64 clone and merge tests ──────────────────────────────

#[test]
fn meshgl_clone_is_independent() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let mesh = MeshGL::new(&verts, n_props, &indices).expect("valid MeshGL");
    let clone = mesh.clone();
    assert_eq!(mesh.num_vert(), clone.num_vert());
    assert_eq!(mesh.num_tri(), clone.num_tri());
    // Drop original, clone should still be valid.
    drop(mesh);
    assert!(clone.num_vert() > 0);
}

#[test]
fn meshgl64_clone_is_independent() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh = MeshGL64::new(&verts, n_props, &indices).expect("valid MeshGL64");
    let clone = mesh.clone();
    assert_eq!(mesh.num_vert(), clone.num_vert());
    drop(mesh);
    assert!(clone.num_vert() > 0);
}

#[test]
fn meshgl_merge_smoke() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let mesh = MeshGL::new(&verts, n_props, &indices).expect("valid MeshGL");
    let merged = mesh.merge(0.0);
    assert_eq!(merged.num_prop(), mesh.num_prop());
    assert!(merged.num_vert() <= mesh.num_vert());
}

#[test]
fn meshgl64_merge_smoke() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh = MeshGL64::new(&verts, n_props, &indices).expect("valid MeshGL64");
    let merged = mesh.merge(0.0);
    assert_eq!(merged.num_prop(), mesh.num_prop());
    assert!(merged.num_vert() <= mesh.num_vert());
}

// ── Binding-specific: Drop safety ──────────────────────────────────────

#[test]
fn drop_many_manifolds_no_leak() {
    // Create and drop many manifolds to exercise allocation/deallocation.
    for _ in 0..100 {
        let _ = Manifold::cube(1.0, 1.0, 1.0, false);
    }
}

#[test]
fn drop_many_cross_sections_no_leak() {
    for _ in 0..100 {
        let _ = CrossSection::square(1.0, 1.0, false);
    }
}

#[test]
fn drop_many_bounding_boxes_no_leak() {
    for _ in 0..100 {
        let _ = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    }
}

#[test]
fn drop_many_rects_no_leak() {
    for _ in 0..100 {
        let _ = Rect::new([0.0, 0.0], [1.0, 1.0]);
    }
}

// ── Binding-specific: Send across threads ──────────────────────────────

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn manifold_send_across_thread() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let vol = std::thread::spawn(move || cube.volume()).join().unwrap();
    assert_relative_eq!(vol, 1000.0, epsilon = 1.0);
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn cross_section_send_across_thread() {
    let cs = CrossSection::square(10.0, 10.0, false);
    let area = std::thread::spawn(move || cs.area()).join().unwrap();
    assert_relative_eq!(area, 100.0, epsilon = 1.0);
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn bounding_box_send_across_thread() {
    let bb = BoundingBox::new([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let center = std::thread::spawn(move || bb.center()).join().unwrap();
    assert_relative_eq!(center[0], 5.0, epsilon = 1e-10);
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn rect_send_across_thread() {
    let r = Rect::new([0.0, 0.0], [10.0, 10.0]);
    let center = std::thread::spawn(move || r.center()).join().unwrap();
    assert_relative_eq!(center[0], 5.0, epsilon = 1e-10);
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn meshgl64_send_across_thread() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh = MeshGL64::new(&verts, n_props, &indices).expect("valid MeshGL64");
    let nv = std::thread::spawn(move || mesh.num_vert()).join().unwrap();
    assert!(nv > 0);
}

// ── Binding-specific: Sync (concurrent shared reads) ───────────────────

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn manifold_sync_concurrent_reads() {
    let cube = std::sync::Arc::new(Manifold::cube(10.0, 10.0, 10.0, true));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let c = std::sync::Arc::clone(&cube);
            std::thread::spawn(move || c.volume())
        })
        .collect();
    for h in handles {
        let vol = h.join().unwrap();
        assert_relative_eq!(vol, 1000.0, epsilon = 1.0);
    }
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn cross_section_sync_concurrent_reads() {
    let cs = std::sync::Arc::new(CrossSection::square(10.0, 10.0, false));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let c = std::sync::Arc::clone(&cs);
            std::thread::spawn(move || c.area())
        })
        .collect();
    for h in handles {
        let area = h.join().unwrap();
        assert_relative_eq!(area, 100.0, epsilon = 1.0);
    }
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn meshgl64_sync_concurrent_reads() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh =
        std::sync::Arc::new(MeshGL64::new(&verts, n_props, &indices).expect("valid MeshGL64"));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let m = std::sync::Arc::clone(&mesh);
            std::thread::spawn(move || m.num_vert())
        })
        .collect();
    for h in handles {
        assert!(h.join().unwrap() > 0);
    }
}

// ── Binding-specific: FFI data integrity ───────────────────────────────

#[test]
fn mesh_f64_buffer_sizes_consistent() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    // Verify internal consistency.
    assert_eq!(verts.len() % n_props, 0);
    assert_eq!(indices.len() % 3, 0);
    let n_verts = verts.len() / n_props;
    let n_tris = indices.len() / 3;
    assert_eq!(n_verts, cube.num_vert());
    assert_eq!(n_tris, cube.num_tri());
    // All indices should be in range.
    for &idx in &indices {
        assert!(
            (idx as usize) < n_verts,
            "index {idx} out of range for {n_verts} verts"
        );
    }
}

#[test]
fn mesh_f32_buffer_sizes_consistent() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    assert_eq!(verts.len() % n_props, 0);
    assert_eq!(indices.len() % 3, 0);
    let n_verts = verts.len() / n_props;
    for &idx in &indices {
        assert!(
            (idx as usize) < n_verts,
            "index {idx} out of range for {n_verts} verts"
        );
    }
}

#[test]
fn bounding_box_from_manifold_matches_mesh_extents() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let bb = cube.bounding_box().unwrap();
    let (verts, n_props, _) = cube.to_mesh_f64();
    // Every vertex position should be within the bounding box.
    for chunk in verts.chunks(n_props) {
        let (x, y, z) = (chunk[0], chunk[1], chunk[2]);
        assert!(
            bb.contains_point([x, y, z]),
            "vertex ({x}, {y}, {z}) not in bbox {:?}..{:?}",
            bb.min(),
            bb.max()
        );
    }
}

// ── Binding-specific: edge cases at FFI boundary ───────────────────────

#[test]
fn empty_manifold_operations_dont_crash() {
    let e = Manifold::empty();
    assert!(e.is_empty());
    assert_eq!(e.num_vert(), 0);
    assert_eq!(e.num_tri(), 0);
    assert_relative_eq!(e.volume(), 0.0, epsilon = 1e-10);
    assert!(e.bounding_box().is_none());
    // Boolean with empty should return the other operand.
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    let u = cube.union(&e);
    assert_relative_eq!(u.volume(), 1.0, epsilon = 0.01);
}

#[test]
fn empty_cross_section_operations_dont_crash() {
    let e = CrossSection::empty();
    assert!(e.is_empty());
    assert_eq!(e.num_vert(), 0);
    assert_relative_eq!(e.area(), 0.0, epsilon = 1e-10);
    let polys = e.to_polygons();
    assert!(polys.is_empty());
    // decompose() may return an empty vector or a single empty component.
    let _parts = e.decompose();
}

#[test]
fn empty_polygons_from_polygons() {
    let cs = CrossSection::from_polygons(&[]);
    assert!(cs.is_empty());
}

#[test]
fn manifold_clone_is_independent() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let clone = cube.clone();
    drop(cube);
    // Clone should still be fully functional after original is dropped.
    assert_relative_eq!(clone.volume(), 1000.0, epsilon = 1.0);
    assert_eq!(clone.num_vert(), 8);
}

#[test]
fn cross_section_clone_is_independent() {
    let cs = CrossSection::square(10.0, 10.0, false);
    let clone = cs.clone();
    drop(cs);
    assert_relative_eq!(clone.area(), 100.0, epsilon = 1.0);
}

// ── Binding-specific: callback catch_unwind ────────────────────────────

fn assert_panic_message(result: std::thread::Result<()>, expected: &str) {
    let payload = match result {
        Ok(()) => panic!("expected callback panic"),
        Err(payload) => payload,
    };
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    assert_eq!(message, Some(expected));
}

#[test]
fn warp_callback_doesnt_crash_on_identity() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, true);
    let warped = cube.warp(|x, y, z| [x, y, z]);
    assert_relative_eq!(warped.volume(), cube.volume(), epsilon = 1.0);
}

#[test]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn warp_callback_panic_resumes_after_ffi() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, true);
    let result = std::panic::catch_unwind(|| {
        let _ = cube.warp(|_, _, _| panic!("warp panic"));
    });
    assert_panic_message(result, "warp panic");
}

#[test]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn set_properties_callback_panic_resumes_after_ffi() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, true);
    let result = std::panic::catch_unwind(|| {
        let _ = cube.set_properties(3, |_, _, _| panic!("properties panic"));
    });
    assert_panic_message(result, "properties panic");
}

#[test]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn from_sdf_callback_panic_resumes_after_ffi() {
    let result = std::panic::catch_unwind(|| {
        let _ = Manifold::from_sdf(
            |_, _, _| panic!("sdf panic"),
            ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
            1.0,
            0.0,
            0.01,
        );
    });
    assert_panic_message(result, "sdf panic");
}

#[test]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn from_sdf_seq_callback_panic_resumes_after_ffi() {
    let result = std::panic::catch_unwind(|| {
        let _ = Manifold::from_sdf_seq(
            |_, _, _| panic!("sdf panic"),
            ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
            1.0,
            0.0,
            0.01,
        );
    });
    assert_panic_message(result, "sdf panic");
}

#[test]
fn cross_section_warp_identity() {
    let cs = CrossSection::square(10.0, 10.0, false);
    let warped = cs.warp(|x, y| [x, y]);
    assert_relative_eq!(warped.area(), cs.area(), epsilon = 1.0);
}

#[test]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn cross_section_warp_callback_panic_resumes_after_ffi() {
    let cs = CrossSection::square(10.0, 10.0, false);
    let result = std::panic::catch_unwind(|| {
        let _ = cs.warp(|_, _| panic!("cross-section warp panic"));
    });
    assert_panic_message(result, "cross-section warp panic");
}

// ── Binding-specific: bounds() returns rich Rect ───────────────────────

#[test]
fn cross_section_bounds_returns_rect_with_methods() {
    let cs = CrossSection::square(10.0, 6.0, false);
    let r = cs.bounds();
    // Verify accessors beyond min/max work.
    assert_relative_eq!(r.dimensions()[0], 10.0, epsilon = 0.1);
    assert_relative_eq!(r.dimensions()[1], 6.0, epsilon = 0.1);
    assert_relative_eq!(r.center()[0], 5.0, epsilon = 0.1);
    assert_relative_eq!(r.center()[1], 3.0, epsilon = 0.1);
    assert!(!r.is_empty());
    assert!(r.is_finite());
    assert!(r.contains_point([5.0, 3.0]));
    assert!(!r.contains_point([15.0, 3.0]));
}

// ── Binding-specific: batch operations clean up properly ───────────────

#[test]
fn batch_union_many_doesnt_leak() {
    let parts: Vec<_> = (0..50)
        .map(|i| Manifold::sphere(1.0, 8).translate(i as f64 * 3.0, 0.0, 0.0))
        .collect();
    let combined = Manifold::batch_union(&parts);
    assert!(!combined.is_empty());
}

#[test]
fn cross_section_batch_union_many_doesnt_leak() {
    let parts: Vec<_> = (0..50)
        .map(|i| CrossSection::circle(1.0, 8).translate(i as f64 * 3.0, 0.0))
        .collect();
    let combined = CrossSection::batch_union(&parts);
    assert!(!combined.is_empty());
}

// ── Binding-specific: split/decompose ownership ────────────────────────

#[test]
fn split_by_plane_both_halves_usable() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let (pos, neg) = cube.split_by_plane([1.0, 0.0, 0.0], 0.0);
    // Both halves should be independently usable.
    assert!(!pos.is_empty());
    assert!(!neg.is_empty());
    let pos_vol = pos.volume();
    let neg_vol = neg.volume();
    assert_relative_eq!(pos_vol + neg_vol, 1000.0, epsilon = 5.0);
    // Drop one half, other should still work.
    drop(pos);
    assert_relative_eq!(neg.volume(), neg_vol, epsilon = 0.01);
}

#[test]
fn decompose_parts_are_independent() {
    let a = Manifold::cube(5.0, 5.0, 5.0, false);
    let b = Manifold::cube(5.0, 5.0, 5.0, false).translate(20.0, 0.0, 0.0);
    let composed = Manifold::batch_union(&[a, b]);
    let parts = composed.decompose();
    assert_eq!(parts.len(), 2);
    // Drop composed, parts should still work.
    drop(composed);
    assert_relative_eq!(parts[0].volume(), 125.0, epsilon = 1.0);
    assert_relative_eq!(parts[1].volume(), 125.0, epsilon = 1.0);
}

#[test]
fn convex_decomposition() {
    let l_shape = &Manifold::cube(2.0, 2.0, 1.0, false)
        - &Manifold::cube(2.0, 2.0, 2.0, false).translate(1.0, 1.0, -0.5);
    let pieces = l_shape.convex_decomposition(0.0);
    assert_eq!(pieces.len(), 2);
    let volume: f64 = pieces.iter().map(Manifold::volume).sum();
    assert_relative_eq!(volume, 3.0, epsilon = 1e-6);
    assert_eq!(l_shape.convex_decomposition(10.0).len(), 1);
    assert!(Manifold::empty().convex_decomposition(0.0).is_empty());
}

// ── Remaining coverage: batch_hull ─────────────────────────────────────

#[test]
fn manifold_batch_hull() {
    let a = Manifold::cube(2.0, 2.0, 2.0, true);
    let b = Manifold::cube(2.0, 2.0, 2.0, true).translate(10.0, 0.0, 0.0);
    let hull = Manifold::batch_hull(&[a, b]);
    assert!(!hull.is_empty());
    // Hull of two separated cubes should be larger than either.
    assert!(hull.volume() > 8.0);
}

#[test]
fn cross_section_batch_hull() {
    let a = CrossSection::square(2.0, 2.0, true);
    let b = CrossSection::square(2.0, 2.0, true).translate(10.0, 0.0);
    let hull = CrossSection::batch_hull(&[a, b]);
    assert!(!hull.is_empty());
    assert!(hull.area() > 4.0);
}

// ── Remaining coverage: CrossSection rotate, mirror ────────────────────

#[test]
fn cross_section_rotate() {
    let cs = CrossSection::square(10.0, 2.0, true);
    let rotated = cs.rotate(90.0);
    // After 90-degree rotation, width and height should swap.
    let r = rotated.bounds();
    let dims = r.dimensions();
    assert_relative_eq!(dims[0], 2.0, epsilon = 0.1);
    assert_relative_eq!(dims[1], 10.0, epsilon = 0.1);
}

#[test]
fn cross_section_mirror() {
    let cs = CrossSection::square(10.0, 10.0, false);
    let mirrored = cs.mirror(1.0, 0.0); // mirror across Y axis
    let r = mirrored.bounds();
    // Original is [0,10] x [0,10]; mirrored across Y axis becomes [-10,0] x [0,10].
    assert!(r.min()[0] < 0.0);
}

// ── Remaining coverage: quality globals ────────────────────────────────

#[test]
fn circular_quality_segments_for() {
    assert_eq!(CircularQuality::from(42).segments_for(1.0), 42);
    let default = CircularQuality::default();
    let fine = CircularQuality {
        min_edge_length: 0.1,
        ..CircularQuality::default()
    };
    assert!(default.segments_for(10.0) > 0);
    assert!(fine.segments_for(1.0) > default.segments_for(1.0));
}

#[test]
fn circular_quality_from_segment_count_matches_struct() {
    let by_count = Manifold::sphere(2.0, 24);
    let by_struct = Manifold::sphere(
        2.0,
        CircularQuality {
            segments: 24,
            ..CircularQuality::default()
        },
    );
    assert_eq!(by_count.num_vert(), by_struct.num_vert());
    assert_eq!(
        Manifold::sphere(2.0, 0).num_vert(),
        Manifold::sphere(2.0, CircularQuality::default()).num_vert()
    );
}

#[test]
fn circular_quality_controls_circle_and_offset() {
    assert_eq!(CrossSection::circle(1.0, 7).num_vert(), 7);
    let coarse = CrossSection::square(1.0, 1.0, true).offset(1.0, JoinType::Round, 2.0, 4);
    let fine = CrossSection::square(1.0, 1.0, true).offset(1.0, JoinType::Round, 2.0, 64);
    assert!(fine.num_vert() > coarse.num_vert());
}

#[test]
fn circular_quality_for_divisions_sets_a_partial_revolve() {
    let q = CircularQuality::for_divisions(5, 90.0);
    let profile = CrossSection::square(1.0, 1.0, false).translate(1.0, 0.0);
    let quarter = Manifold::revolve(&profile, q, 90.0);
    assert!(quarter.status().is_ok());
    // A square profile has 4 vertices, and 5 divisions give 6 rings of them.
    assert_eq!(quarter.num_vert(), 4 * 6);
    // A full circle has at least 3 segments, so half a turn gets at least 2.
    let half = Manifold::revolve(&profile, CircularQuality::for_divisions(1, 180.0), 180.0);
    assert_eq!(half.num_vert(), 4 * 3);
}

#[test]
fn partial_revolve_takes_a_full_circle_segment_count() {
    // 16 segments per full circle leave 4 divisions for a quarter turn.
    let profile = CrossSection::square(1.0, 1.0, false).translate(1.0, 0.0);
    let quarter = Manifold::revolve(&profile, 16, 90.0);
    assert!(quarter.status().is_ok());
    assert_eq!(quarter.num_vert(), 4 * 5);
}

#[test]
fn reserve_ids_returns_incrementing() {
    let first = reserve_ids(5);
    let second = reserve_ids(5);
    // Second batch should start after first.
    assert!(second >= first + 5, "expected {second} >= {} + 5", first);
}

// ── Remaining coverage: Debug formatting ───────────────────────────────

#[test]
fn debug_formatting_manifold() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    let dbg = format!("{cube:?}");
    assert!(dbg.contains("Manifold"));
    assert!(dbg.contains("ptr"));
}

#[test]
fn debug_formatting_cross_section() {
    let cs = CrossSection::square(1.0, 1.0, false);
    let dbg = format!("{cs:?}");
    assert!(dbg.contains("CrossSection"));
}

#[test]
fn debug_formatting_bounding_box() {
    let bb = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let dbg = format!("{bb:?}");
    assert!(dbg.contains("BoundingBox"));
}

#[test]
fn debug_formatting_rect() {
    let r = Rect::new([0.0, 0.0], [1.0, 1.0]);
    let dbg = format!("{r:?}");
    assert!(dbg.contains("Rect"));
}

// ── Remaining coverage: operator overloads ──────────────────────────────

#[test]
fn manifold_operator_add_union() {
    let a = Manifold::cube(10.0, 10.0, 10.0, true);
    let b = Manifold::cube(10.0, 10.0, 10.0, true).translate(5.0, 0.0, 0.0);
    let result = &a + &b;
    assert!(result.volume() > 1000.0);
    assert!(result.volume() < 2000.0);
}

#[test]
fn manifold_operator_sub_difference() {
    let a = Manifold::cube(10.0, 10.0, 10.0, true);
    let b = Manifold::cube(10.0, 10.0, 10.0, true);
    let result = &a - &b;
    assert!(result.is_empty() || result.volume() < 1.0);
}

#[test]
fn manifold_operator_xor_intersection() {
    let a = Manifold::cube(10.0, 10.0, 10.0, true);
    let b = Manifold::cube(10.0, 10.0, 10.0, true).translate(5.0, 0.0, 0.0);
    let result = &a ^ &b;
    assert!(result.volume() > 0.0);
    assert!(result.volume() < 1000.0);
}

#[test]
fn cross_section_operator_add() {
    let a = CrossSection::square(10.0, 10.0, true);
    let b = CrossSection::square(10.0, 10.0, true).translate(5.0, 0.0);
    let result = &a + &b;
    assert!(result.area() > 100.0);
}

#[test]
fn cross_section_operator_sub() {
    let a = CrossSection::square(10.0, 10.0, true);
    let b = CrossSection::square(10.0, 10.0, true);
    let result = &a - &b;
    assert!(result.is_empty() || result.area() < 1.0);
}

#[test]
fn cross_section_operator_xor() {
    let a = CrossSection::square(10.0, 10.0, true);
    let b = CrossSection::square(10.0, 10.0, true).translate(5.0, 0.0);
    let result = &a ^ &b;
    assert!(result.area() > 0.0);
    assert!(result.area() < 100.0);
}

// ── MeshGL/MeshGL64 advanced accessors ─────────────────────────────────

#[test]
fn meshgl_accessors_return_consistent_lengths() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let mesh = MeshGL::new(&verts, n_props, &indices).expect("valid MeshGL");
    // merge vectors should be paired
    assert_eq!(mesh.merge_from_vert().len(), mesh.merge_to_vert().len());
    // face_id is either empty or has one per triangle
    let fid = mesh.face_id();
    assert!(fid.is_empty() || fid.len() == mesh.num_tri());
    // tangents are either empty or 4 floats per halfedge (3 halfedges per tri)
    let tang = mesh.halfedge_tangent();
    assert!(tang.is_empty() || tang.len() == mesh.num_tri() * 3 * 4);
}

#[test]
fn meshgl64_accessors_return_consistent_lengths() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh = MeshGL64::new(&verts, n_props, &indices).expect("valid MeshGL64");
    assert_eq!(mesh.merge_from_vert().len(), mesh.merge_to_vert().len());
    let fid = mesh.face_id();
    assert!(fid.is_empty() || fid.len() == mesh.num_tri());
    let tang = mesh.halfedge_tangent();
    assert!(tang.is_empty() || tang.len() == mesh.num_tri() * 3 * 4);
}

#[test]
fn meshgl_run_accessors_consistent() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false).as_original(-1);
    let mesh = cube.to_meshgl();
    let ri = mesh.run_index();
    let ro = mesh.run_original_id();
    let rt = mesh.run_transform();
    // This cube exports one run, and run_index ends with the index count.
    assert_eq!(ro, [cube.original_id() as u32]);
    assert_eq!(ri, [0, mesh.num_tri() as u32 * 3]);
    // An original exports no transform.
    assert!(rt.is_empty());
}

#[test]
fn meshgl64_run_accessors_consistent() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false).as_original(-1);
    let mesh = cube.to_meshgl64();
    let ri = mesh.run_index();
    let ro = mesh.run_original_id();
    let rt = mesh.run_transform();
    assert_eq!(ro, [cube.original_id() as u32]);
    assert_eq!(ri, [0, mesh.num_tri() as u64 * 3]);
    assert!(rt.is_empty());
}

// ── Smooth constructors ────────────────────────────────────────────────

// -- ExecutionContext static factories (v3.5.1) -------------------------

#[test]
fn from_sdf_with_context_creates_manifold() {
    let ctx = manifold3d::ExecutionContext::new();
    // SDF for a sphere of radius 5, evaluated on the context directly.
    let result = Manifold::from_sdf_with_context(
        &ctx,
        |x, y, z| 5.0 - (x * x + y * y + z * z).sqrt(),
        ([-6.0, -6.0, -6.0], [6.0, 6.0, 6.0]),
        1.0,
        0.0,
        0.05,
    );
    assert!(!result.is_empty());
    assert!(result.volume() > 0.0);
    // Fresh context, evaluation ran to completion: not cancelled.
    assert!(!ctx.is_cancelled());
}

#[test]
fn from_sdf_seq_with_context_creates_manifold() {
    let ctx = manifold3d::ExecutionContext::new();
    let mut calls = 0_u64;
    let result = Manifold::from_sdf_seq_with_context(
        &ctx,
        |x, y, z| {
            calls += 1; // FnMut: exercises the sequential trampoline.
            5.0 - (x * x + y * y + z * z).sqrt()
        },
        ([-6.0, -6.0, -6.0], [6.0, 6.0, 6.0]),
        1.0,
        0.0,
        0.05,
    );
    assert!(!result.is_empty());
    assert!(calls > 0);
}

#[test]
fn from_sdf_with_context_precancelled_does_not_crash() {
    // A pre-cancelled context should let the factory bail without UB. We only
    // assert it returns and the context stays cancelled (sticky), not the
    // exact result shape - upstream may return an empty manifold.
    let ctx = manifold3d::ExecutionContext::new();
    ctx.cancel();
    let _result = Manifold::from_sdf_with_context(
        &ctx,
        |x, y, z| 5.0 - (x * x + y * y + z * z).sqrt(),
        ([-6.0, -6.0, -6.0], [6.0, 6.0, 6.0]),
        1.0,
        0.0,
        0.05,
    );
    assert!(ctx.is_cancelled());
}

#[test]
fn from_meshgl64_with_context_roundtrips() {
    let cube = Manifold::cube(2.0, 2.0, 2.0, true);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh = MeshGL64::new(&verts, n_props, &indices).expect("valid MeshGL64");
    let ctx = manifold3d::ExecutionContext::new();
    let rebuilt = Manifold::from_meshgl64_with_context(&ctx, &mesh)
        .expect("MeshGL64 should produce a manifold");
    assert_relative_eq!(rebuilt.volume(), cube.volume(), epsilon = 0.01);
}

#[test]
fn from_meshgl_with_context_roundtrips() {
    let cube = Manifold::cube(2.0, 2.0, 2.0, true);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let mesh = MeshGL::new(&verts, n_props, &indices).expect("valid MeshGL");
    let ctx = manifold3d::ExecutionContext::new();
    let rebuilt =
        Manifold::from_meshgl_with_context(&ctx, &mesh).expect("MeshGL should produce a manifold");
    assert_relative_eq!(rebuilt.volume(), cube.volume(), epsilon = 0.01);
}

// ── CrossSection gaps ──────────────────────────────────────────────────

#[test]
fn cross_section_from_simple_polygon() {
    let points = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
    let cs = CrossSection::from_simple_polygon_with_fill_rule(&points, FillRule::EvenOdd);
    assert_relative_eq!(cs.area(), 100.0, epsilon = 0.1);
}

#[test]
fn cross_section_from_simple_polygon_default_is_positive() {
    let cw_square = vec![[0.0, 0.0], [0.0, 10.0], [10.0, 10.0], [10.0, 0.0]];
    let default_cs = CrossSection::from_simple_polygon(&cw_square);
    let positive_cs =
        CrossSection::from_simple_polygon_with_fill_rule(&cw_square, FillRule::Positive);
    assert_relative_eq!(default_cs.area(), positive_cs.area(), epsilon = 0.1);
}

#[test]
fn cross_section_hull_simple_polygon() {
    // The hull of the L-shape is the square minus the 5x5 right triangle
    // cut off by the diagonal from (10, 5) to (5, 10): 100 - 12.5.
    let points = vec![
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 5.0],
        [5.0, 5.0],
        [5.0, 10.0],
        [0.0, 10.0],
    ];
    let hull = CrossSection::hull_simple_polygon(&points);
    assert_relative_eq!(hull.area(), 87.5, epsilon = 1e-9);
}

#[test]
fn cross_section_hull_polygons() {
    let polygons = vec![
        vec![[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]],
        vec![[10.0, 10.0], [15.0, 10.0], [15.0, 15.0], [10.0, 15.0]],
    ];
    let hull = CrossSection::hull_polygons(&polygons);
    // Hull of two separated squares should be larger than either
    assert!(hull.area() > 25.0);
}

#[test]
fn cross_section_from_simple_polygon_empty() {
    let cs = CrossSection::from_simple_polygon_with_fill_rule(&[], FillRule::EvenOdd);
    assert!(cs.is_empty());
}

// ── Generic boolean ────────────────────────────────────────────────────

#[test]
fn manifold_boolean_union() {
    let a = Manifold::cube(10.0, 10.0, 10.0, true);
    let b = Manifold::cube(10.0, 10.0, 10.0, true).translate(5.0, 0.0, 0.0);
    let result = a.boolean(&b, OpType::Add);
    assert!(result.volume() > 1000.0);
    assert!(result.volume() < 2000.0);
}

#[test]
fn cross_section_boolean_subtract() {
    let a = CrossSection::square(10.0, 10.0, true);
    let b = CrossSection::square(5.0, 5.0, true);
    let result = a.boolean(&b, OpType::Subtract);
    assert_relative_eq!(result.area(), 75.0, epsilon = 0.1);
}

// ── MeshGL64 OBJ I/O ──────────────────────────────────────────────────

#[test]
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn meshgl64_obj_round_trip() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let mesh = MeshGL64::new(&verts, n_props, &indices).expect("valid MeshGL64");
    let obj = mesh.to_obj();
    assert!(!obj.is_empty());
    assert!(obj.contains("v "));
    assert!(obj.contains("f "));

    let mesh2 = MeshGL64::from_obj(&obj).unwrap();
    assert!(mesh2.num_vert() > 0);
    assert!(mesh2.num_tri() > 0);
}

// ── MeshGL with tangents ───────────────────────────────────────────────

#[test]
fn meshgl_with_halfedge_tangents() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let n_tris = indices.len() / 3;
    // 4 floats per halfedge, 3 halfedges per triangle. Distinct values, so
    // a reorder or a zero-fill would show.
    let tangents: Vec<f32> = (0..n_tris * 3 * 4).map(|i| i as f32 * 0.25 + 1.0).collect();
    let options = MeshGLOptions::new().halfedge_tangents(&tangents);
    let mesh = MeshGL::new_with_options(&verts, n_props, &indices, options).expect("valid MeshGL");
    assert_eq!(mesh.num_vert(), verts.len() / n_props);
    assert_eq!(mesh.num_tri(), n_tris);
    assert_eq!(mesh.halfedge_tangent(), tangents);
}

#[test]
fn meshgl64_with_halfedge_tangents() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let n_tris = indices.len() / 3;
    let tangents: Vec<f64> = (0..n_tris * 3 * 4).map(|i| i as f64 * 0.25 + 1.0).collect();
    let options = MeshGL64Options::new().halfedge_tangents(&tangents);
    let mesh =
        MeshGL64::new_with_options(&verts, n_props, &indices, options).expect("valid MeshGL64");
    assert_eq!(mesh.num_vert(), verts.len() / n_props);
    assert_eq!(mesh.num_tri(), n_tris);
    assert_eq!(mesh.halfedge_tangent(), tangents);
}

#[test]
fn sys_options_init_builds_a_mesh() {
    use manifold3d_sys::{
        manifold_delete_meshgl, manifold_delete_meshgl64, manifold_meshgl_num_tri,
        manifold_meshgl_options_init, manifold_meshgl_w_options, manifold_meshgl64_num_tri,
        manifold_meshgl64_options_init, manifold_meshgl64_w_options,
    };
    // Usable in a const context, with every field empty and struct_size
    // exact, as the static inline helpers in types.h give.
    const OPTIONS: manifold3d_sys::ManifoldMeshGLOptions = manifold_meshgl_options_init();
    const OPTIONS64: manifold3d_sys::ManifoldMeshGL64Options = manifold_meshgl64_options_init();
    assert_eq!(
        OPTIONS.struct_size,
        std::mem::size_of::<manifold3d_sys::ManifoldMeshGLOptions>()
    );
    assert_eq!(
        OPTIONS64.struct_size,
        std::mem::size_of::<manifold3d_sys::ManifoldMeshGL64Options>()
    );
    let o = OPTIONS;
    assert!(o.run_indices.is_null() && o.run_original_ids.is_null());
    assert!(o.merge_from_vert.is_null() && o.merge_to_vert.is_null());
    assert!(o.halfedge_tangents.is_null() && o.run_transform.is_null());
    assert!(o.run_flags.is_null() && o.face_id.is_null());
    assert_eq!(
        [
            o.run_indices_length,
            o.run_original_ids_length,
            o.merge_verts_length,
            o.run_transform_length,
            o.run_flags_length
        ],
        [0; 5]
    );
    let o = OPTIONS64;
    assert!(o.run_indices.is_null() && o.run_original_ids.is_null());
    assert!(o.merge_from_vert.is_null() && o.merge_to_vert.is_null());
    assert!(o.halfedge_tangents.is_null() && o.run_transform.is_null());
    assert!(o.run_flags.is_null() && o.face_id.is_null());
    assert_eq!(
        [
            o.run_indices_length,
            o.run_original_ids_length,
            o.merge_verts_length,
            o.run_transform_length,
            o.run_flags_length
        ],
        [0; 5]
    );

    // And upstream accepts them: it aborts on a bad struct_size.
    let verts32 = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let tris32 = [0u32, 1, 2];
    let options = manifold_meshgl_options_init();
    // SAFETY: the buffers hold 3 vertices of 3 properties and 1 triangle,
    // options points at no arrays, and the call returns a new handle.
    let mesh =
        unsafe { manifold_meshgl_w_options(verts32.as_ptr(), 3, 3, tris32.as_ptr(), 1, &options) };
    // SAFETY: mesh is the valid handle returned above.
    assert_eq!(unsafe { manifold_meshgl_num_tri(mesh) }, 1);
    // SAFETY: mesh is valid and not used after this.
    unsafe { manifold_delete_meshgl(mesh) };

    let verts64 = [0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let tris64 = [0u64, 1, 2];
    let options64 = manifold_meshgl64_options_init();
    // SAFETY: as above, for the 64-bit buffers.
    let mesh64 = unsafe {
        manifold_meshgl64_w_options(verts64.as_ptr(), 3, 3, tris64.as_ptr(), 1, &options64)
    };
    // SAFETY: mesh64 is the valid handle returned above.
    assert_eq!(unsafe { manifold_meshgl64_num_tri(mesh64) }, 1);
    // SAFETY: mesh64 is valid and not used after this.
    unsafe { manifold_delete_meshgl64(mesh64) };
}

// ── 4.0 behavior changes that compile unchanged ────────────────────────

#[test]
fn decompose_keeps_a_void_with_its_shell() {
    // 3.x returned the inner void as a second, inside-out manifold.
    let hollow = &Manifold::cube(10.0, 10.0, 10.0, true) - &Manifold::cube(5.0, 5.0, 5.0, true);
    let parts = hollow.decompose();
    assert_eq!(parts.len(), 1);
    assert_relative_eq!(parts[0].volume(), 1000.0 - 125.0, epsilon = 1e-6);
}

#[test]
fn cross_section_simplify_zero_scales_with_coordinates() {
    // A square of side `size` with one extra vertex 1e-8 off its top edge.
    // A literal zero tolerance would keep that vertex at any size. Upstream's
    // tolerance at 0 scales with the coordinates, so it keeps it at 10 and
    // drops it at 1e6.
    let simplified_verts = |size: f64| {
        let poly = vec![vec![
            [0.0, 0.0],
            [size, 0.0],
            [size, size],
            [size / 2.0, size + 1e-8],
            [0.0, size],
        ]];
        let cs = CrossSection::from_polygons(&poly);
        assert_eq!(cs.num_vert(), 5);
        cs.simplify(0.0).num_vert()
    };
    assert_eq!(simplified_verts(10.0), 5);
    assert_eq!(simplified_verts(1e6), 4);
}

#[test]
fn sphere_segments_round_up_to_a_multiple_of_four() {
    // 0.4's set_circular_segments(10) gave spheres 8 segments (rounded
    // down). The per-call count that replaces it rounds up, to 12.
    let verts = |segments: i32| Manifold::sphere(1.0, segments).num_vert();
    assert_eq!(verts(10), verts(12));
    assert_eq!(verts(9), verts(12));
    assert_ne!(verts(8), verts(12));
}

// ── Test gap coverage (from deep review W5) ────────────────────────────

#[test]
fn from_sdf_seq_sphere() {
    let sphere = Manifold::from_sdf_seq(
        |x, y, z| 5.0 - (x * x + y * y + z * z).sqrt(),
        ([-6.0, -6.0, -6.0], [6.0, 6.0, 6.0]),
        0.5,
        0.0,
        0.001,
    );
    assert!(!sphere.is_empty());
    let ball = 4.0 / 3.0 * std::f64::consts::PI * 125.0;
    assert_relative_eq!(sphere.volume(), ball, max_relative = 0.02);
}

#[test]
fn calculate_normals_writes_unit_normals_to_properties_3_to_5() {
    let sphere = Manifold::sphere(5.0, 32).calculate_normals(60.0);
    let (v64, n64, _) = sphere.to_mesh_f64();
    let (v32, n32, _) = sphere.to_mesh_f32();
    let v32: Vec<f64> = v32.into_iter().map(f64::from).collect();
    for (verts, n_props) in [(v64, n64), (v32, n32)] {
        assert!(n_props >= 6);
        for vert in verts.chunks(n_props) {
            let len = (vert[3].powi(2) + vert[4].powi(2) + vert[5].powi(2)).sqrt();
            assert_relative_eq!(len, 1.0, epsilon = 1e-5);
        }
    }
}

#[test]
fn ray_hit_reports_original_and_face_ids() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f64();
    let n_tri = indices.len() / 3;
    let face_ids: Vec<u64> = (0..n_tri as u64).map(|i| 100 + i).collect();
    let id = reserve_ids(1);
    let mesh = MeshGL64::new_with_options(
        &verts,
        n_props,
        &indices,
        MeshGL64Options::new().runs(&[0], &[id]).face_id(&face_ids),
    )
    .expect("valid options");
    let m = Manifold::from_meshgl64(&mesh).expect("valid manifold");

    let hits = m.ray_cast([-1.0, 0.5, 0.5], [2.0, 0.5, 0.5]);
    assert_eq!(hits.len(), 2);
    for hit in &hits {
        assert_eq!(hit.original_id, id);
        assert!((0.0..=1.0).contains(&hit.distance));
        // The face ID is one of the two input triangles on the cube face hit.
        let x = hit.position[0].round();
        let on_face: Vec<u32> = (0..n_tri)
            .filter(|&t| {
                (0..3).all(|k| {
                    let v = indices[3 * t + k] as usize;
                    verts[v * n_props] == x
                })
            })
            .map(|t| 100 + t as u32)
            .collect();
        assert_eq!(on_face.len(), 2);
        assert!(on_face.contains(&hit.face_id), "{hit:?} not in {on_face:?}");
    }

    // The face IDs carry through to the output mesh.
    let out = m.to_meshgl64().face_id();
    assert_eq!(out.len(), n_tri);
    assert!(out.iter().all(|f| (100..100 + n_tri as u64).contains(f)));

    // An untracked primitive reports zeros.
    let hits = cube.ray_cast([-1.0, 0.5, 0.5], [2.0, 0.5, 0.5]);
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().all(|h| h.original_id == 0 && h.face_id == 0));
}

#[test]
fn meshgl_options_run_transform_flags_and_face_id_round_trip() {
    let verts: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u32> = vec![0, 1, 2];
    #[rustfmt::skip]
    let transform: Vec<f32> = vec![
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        5.0, 6.0, 7.0,
    ];
    let mesh = MeshGL::new_with_options(
        &verts,
        3,
        &indices,
        MeshGLOptions::new()
            .runs(&[0, 3], &[9])
            .run_transform(&transform)
            .run_flags(&[2])
            .face_id(&[4]),
    )
    .expect("valid options");
    assert_eq!(mesh.run_transform(), transform);
    assert_eq!(mesh.run_flags(), vec![2]);
    assert!(mesh.has_normals(0));
    assert_eq!(mesh.face_id(), vec![4]);
}

#[test]
fn face_ids_above_i32_max_fail_construction() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let n_tri = indices.len() / 3;
    let build = |id: u32| {
        let ids = vec![id; n_tri];
        let mesh = MeshGL::new_with_options(
            &verts,
            n_props,
            &indices,
            MeshGLOptions::new().face_id(&ids),
        )
        .expect("the mesh accepts any u32");
        Manifold::from_meshgl(&mesh)
    };
    assert!(build(i32::MAX as u32).is_ok());
    assert!(build(i32::MAX as u32 + 1).is_err());

    let (verts, n_props, indices) = cube.to_mesh_f64();
    let build64 = |id: u64| {
        let ids = vec![id; n_tri];
        let mesh = MeshGL64::new_with_options(
            &verts,
            n_props,
            &indices,
            MeshGL64Options::new().face_id(&ids),
        )
        .expect("the mesh accepts any u64");
        Manifold::from_meshgl64(&mesh)
    };
    assert!(build64(i32::MAX as u64).is_ok());
    assert!(build64(i32::MAX as u64 + 1).is_err());
}

#[test]
fn warp_drops_tangents_and_normal_flags_but_keeps_properties() {
    let smoothed = Manifold::sphere(1.0, 16)
        .calculate_normals(60.0)
        .smooth_by_normals();
    let before = smoothed.to_meshgl64();
    assert!(!before.halfedge_tangent().is_empty());
    assert!(before.has_normals(0));

    for warped in [
        smoothed.warp(|x, y, z| [x, y, z]),
        smoothed.warp_batch(|_| {}),
    ] {
        let after = warped.to_meshgl64();
        assert!(after.halfedge_tangent().is_empty());
        assert!(!after.has_normals(0));
        assert_eq!(after.num_prop(), before.num_prop());
    }
}

#[test]
fn meshgl64_options_reject_bad_face_id_and_unrun_metadata() {
    let verts: Vec<f64> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u64> = vec![0, 1, 2];
    let build = |o| MeshGL64::new_with_options(&verts, 3, &indices, o);
    assert!(build(MeshGL64Options::new().face_id(&[1, 2])).is_err());
    assert!(build(MeshGL64Options::new().face_id(&[])).is_err());
    assert!(build(MeshGL64Options::new().face_id(&[1])).is_ok());
    assert!(build(MeshGL64Options::new().run_flags(&[0])).is_err());
    assert!(build(MeshGL64Options::new().run_transform(&[0.0; 12])).is_err());
}

#[test]
fn meshgl_options_reject_bad_face_id_and_unrun_metadata() {
    let verts: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u32> = vec![0, 1, 2];
    let build = |o| MeshGL::new_with_options(&verts, 3, &indices, o);
    assert!(build(MeshGLOptions::new().face_id(&[1, 2])).is_err());
    assert!(build(MeshGLOptions::new().face_id(&[])).is_err());
    assert!(build(MeshGLOptions::new().face_id(&[1])).is_ok());
    assert!(build(MeshGLOptions::new().run_flags(&[0])).is_err());
    assert!(build(MeshGLOptions::new().run_transform(&[0.0; 12])).is_err());
}

#[test]
fn cross_section_num_contour() {
    let square = CrossSection::square(10.0, 10.0, false);
    assert!(square.num_contour() >= 1);
    let empty = CrossSection::empty();
    assert_eq!(empty.num_contour(), 0);
}

#[test]
fn rect_transform() {
    let r = Rect::new([0.0, 0.0], [10.0, 10.0]);
    // Identity-ish transform (translate by 5, 5)
    let t = r.transform(&[1.0, 0.0, 0.0, 1.0, 5.0, 5.0]);
    let min = t.min();
    assert_relative_eq!(min[0], 5.0, epsilon = 0.01);
    assert_relative_eq!(min[1], 5.0, epsilon = 0.01);
}

#[test]
fn zero_size_cube() {
    let c = Manifold::cube(0.0, 0.0, 0.0, false);
    assert!(c.is_empty());
}

#[test]
fn zero_radius_sphere() {
    let s = Manifold::sphere(0.0, 16);
    assert!(s.is_empty());
}

#[test]
fn manifold_boolean_subtract_and_intersect() {
    let a = Manifold::cube(10.0, 10.0, 10.0, true);
    let b = Manifold::cube(10.0, 10.0, 10.0, true).translate(5.0, 0.0, 0.0);
    let sub = a.boolean(&b, OpType::Subtract);
    assert!(sub.volume() > 0.0);
    assert!(sub.volume() < 1000.0);
    let inter = a.boolean(&b, OpType::Intersect);
    assert!(inter.volume() > 0.0);
    assert!(inter.volume() < 1000.0);
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn meshgl_is_send() {
    let cube = Manifold::cube(5.0, 5.0, 5.0, false);
    let (verts, n_props, indices) = cube.to_mesh_f32();
    let mesh = MeshGL::new(&verts, n_props, &indices).expect("valid MeshGL");
    let handle = std::thread::spawn(move || {
        assert!(mesh.num_vert() > 0);
    });
    handle.join().unwrap();
}

#[test]
fn invalid_mesh_returns_manifold_status_error() {
    // Degenerate triangle indices pointing at the same vertex
    let verts = [0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let tris = [0u64, 0, 0]; // degenerate: all same vertex
    let result = Manifold::from_mesh_f64(&verts, 3, &tris);
    // Should either succeed with an empty/degenerate manifold or return an error
    if let Ok(m) = result {
        assert!(m.is_empty() || m.volume().abs() < 0.001);
    }
}

// ── wasm-specific battle-readiness smoke tests ─────────────────────────
//
// Both tests run on every target — they're not wasm-gated. The point on
// host targets is "still pass after refactors". The point on wasm32 is
// that invalid input returns an error status rather than trapping, and
// that the wasm linear memory grows when manifold needs more of it.

#[test]
fn wasm_smoke_invalid_index_returns_error_not_trap() {
    // Pass an out-of-bounds triangle index. The C++ kernel must detect
    // this and either return a degenerate manifold or surface an error
    // status. Release builds of manifold report this as a status code,
    // not a C++ throw, so it must not trap the wasm module either.
    let verts = [0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let tris = [0u64, 1, 999]; // index 999 is out of bounds (only 3 verts)
    let result = Manifold::from_mesh_f64(&verts, 3, &tris);
    // Pass condition: we got *some* result back without trapping.
    // Either Ok(empty/degenerate) or Err(status) is fine — both prove
    // the error path didn't crash the wasm runtime.
    if let Ok(m) = result {
        assert!(m.is_empty() || m.volume().abs() < 0.001);
    }
}

#[test]
fn wasm_smoke_memory_growth_path() {
    // Allocate enough mesh data to push the wasm linear memory past its
    // initial size. 30 spheres at 32 segments each = ~15k triangles total
    // before the union; intermediate boolean state pushes much higher.
    // If memory growth isn't wired correctly, this traps with OOM.
    let parts: Vec<_> = (0..30)
        .map(|i| Manifold::sphere(2.0, 32).translate(i as f64 * 5.0, 0.0, 0.0))
        .collect();
    let combined = Manifold::batch_union(&parts);
    assert!(!combined.is_empty());
    // Sanity check: 30 disjoint spheres should have nontrivial volume.
    // 4/3 * pi * r^3 = 33.51 per sphere, * 30 ≈ 1005, allow some slack.
    assert!(combined.volume() > 800.0);
}

// ── ExecutionContext tests ──────────────────────────────────────────

#[test]
fn execution_context_initial_state_not_cancelled() {
    let ctx = manifold3d::ExecutionContext::new();
    assert!(!ctx.is_cancelled());
    // Upstream reads "no work scheduled" as complete.
    assert_eq!(ctx.progress(), 1.0);
}

#[test]
fn execution_context_cancel_is_sticky() {
    let ctx = manifold3d::ExecutionContext::new();
    assert!(!ctx.is_cancelled());
    ctx.cancel();
    assert!(ctx.is_cancelled());
    // Sticky: still cancelled on subsequent reads.
    assert!(ctx.is_cancelled());
}

#[test]
#[cfg_attr(
    all(target_arch = "wasm32", target_os = "unknown"),
    ignore = "wasm32-unknown-unknown has no threads"
)]
fn execution_context_cross_thread_cancel() {
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    let ctx = Arc::new(manifold3d::ExecutionContext::new());
    let cancel = Arc::clone(&ctx);

    let handle = thread::spawn(move || {
        // Trivially small sleep — we just want to prove cancel from another
        // thread becomes visible to the original via shared upstream state.
        thread::sleep(Duration::from_millis(5));
        cancel.cancel();
    });

    handle.join().unwrap();
    assert!(ctx.is_cancelled());
}

#[test]
fn manifold_with_context_then_status_no_cancel() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, true);
    let ctx = manifold3d::ExecutionContext::new();
    // Trivial Manifold; evaluation finishes immediately. Exercises the
    // 3.5.0 attach-then-eager-op pattern.
    assert!(cube.with_context(&ctx).status().is_ok());
}

#[test]
fn manifold_with_context_already_cancelled() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, true);
    let ctx = manifold3d::ExecutionContext::new();
    ctx.cancel();
    // Don't assert on the specific status code: upstream may surface
    // cancellation as success for trivial work that doesn't poll the flag,
    // or as a specific cancellation status. Just proves the attach + eager
    // call is well-formed and doesn't panic / leak / crash.
    let _ = cube.with_context(&ctx).status();
}

#[test]
fn manifold_status_returns_no_error_for_basic_cube() {
    use manifold3d_sys::ManifoldError;
    let cube = Manifold::cube(1.0, 1.0, 1.0, true);
    // Bare status() with no context attached: just forces lazy eval.
    assert!(cube.status().is_ok());
    assert_eq!(cube.raw_status(), ManifoldError::NoError);
}

#[test]
fn manifold_with_context_survives_ctx_drop() {
    // A bare cube is a leaf; status() on it can short-circuit without
    // consulting the attached context. Use a real CSG tree so the eager
    // evaluation has to traverse the deferred boolean under the context.
    let tree = &Manifold::cube(1.0, 1.0, 1.0, true) - &Manifold::sphere(0.6, 32);
    let attached = {
        let ctx = manifold3d::ExecutionContext::new();
        tree.with_context(&ctx)
        // ctx drops here. Upstream's WithContext copied ctx's internal
        // shared_ptr into `attached`, so the state must stay alive.
    };
    // If the shared_ptr story were wrong, status() (and the subsequent
    // num_tri()) would read freed memory while walking the boolean.
    assert!(attached.status().is_ok());
    assert!(attached.num_tri() > 0);
}

// ── Sample constructions ────────────────────────────────────────────

#[test]
fn menger_sponge_level_0_is_just_the_cube() {
    use manifold3d::samples::menger_sponge;
    // Level 0 = no tunnels carved → original unit cube, volume 1.0. Also
    // exercises the n=0 early return that prevents the upstream `Fractal`
    // exit-condition bug from infinite-recursing.
    let m = menger_sponge(0);
    assert!(!m.is_empty());
    assert!((m.volume() - 1.0).abs() < 1e-9);
}

#[test]
fn menger_sponge_level_1_produces_six_tunnels() {
    use manifold3d::samples::menger_sponge;
    // Level 1: unit cube minus a 1/3 × 1/3 × 1 square tunnel through each
    // axis. 6 face-windows total. Volume = 1 - 3*(1/9*1) + corrections at
    // intersections; we just sanity-check it's a closed manifold with
    // non-zero volume strictly less than the original cube's.
    let m = menger_sponge(1);
    assert!(!m.is_empty());
    assert!(m.volume() > 0.0);
    assert!(m.volume() < 1.0);
}

#[test]
fn menger_sponge_level_2_has_more_triangles_than_level_1() {
    use manifold3d::samples::menger_sponge;
    let l1 = menger_sponge(1);
    let l2 = menger_sponge(2);
    assert!(l2.num_tri() > l1.num_tri());
}

// ── Run metadata (run flags, backside, normals) ─────────────────────────

#[test]
fn meshgl_run_metadata_defaults_for_a_primitive() {
    let m = Manifold::cube(2.0, 2.0, 2.0, true).to_meshgl();
    assert_eq!(m.num_run(), 1, "an unbooleaned primitive is a single run");
    assert_eq!(m.run_flags().len(), m.num_run());
    assert_eq!(m.run_flags(), vec![0]);
    assert!(!m.backside(0));
    assert!(!m.has_normals(0));
}

#[test]
fn meshgl64_run_metadata_defaults_for_a_primitive() {
    let m = Manifold::cube(2.0, 2.0, 2.0, true).to_meshgl64();
    assert_eq!(m.num_run(), 1);
    assert_eq!(m.run_flags().len(), m.num_run());
    assert!(!m.backside(0));
    assert!(!m.has_normals(0));
}

#[test]
fn difference_marks_the_subtracted_run_as_backside() {
    // Unique original IDs keep the two inputs in separate runs. With the
    // default ID 0 they merge into one.
    let cube = Manifold::cube(2.0, 2.0, 2.0, true).as_original(-1);
    let sphere = Manifold::sphere(0.8, 16).as_original(-1);
    let m = cube.difference(&sphere).to_meshgl64();

    assert_eq!(m.num_run(), 2, "the cube and the subtracted sphere");
    assert!(!m.backside(0), "the cube's own run keeps its orientation");
    assert!(m.backside(1), "the subtracted run is mirrored");

    // The decoders must agree with the raw bits they decode.
    let flags = m.run_flags();
    for (run, flag) in flags.iter().enumerate() {
        assert_eq!(m.backside(run), flag & 1 != 0);
        assert_eq!(m.has_normals(run), flag & 2 != 0);
    }
}

#[test]
fn calculate_normals_sets_the_has_normals_flag() {
    let plain = Manifold::cube(2.0, 2.0, 2.0, true).to_meshgl64();
    assert!(!plain.has_normals(0));

    let m = Manifold::cube(2.0, 2.0, 2.0, true)
        .calculate_normals(60.0)
        .to_meshgl64();
    assert!(m.has_normals(0));
    assert_eq!(m.run_flags(), vec![2], "bit 1, and not the backside bit");
}

#[test]
fn flag_normals_sets_whether_normals_follow_transforms() {
    let ball = Manifold::sphere(1.0, 16).set_properties(3, |new, pos, _| new.copy_from_slice(&pos));
    for flag in [true, false] {
        let mesh = ball
            .flag_normals(flag)
            .rotate(20.0, 40.0, 60.0)
            .to_meshgl64();
        assert_eq!(mesh.has_normals(0), flag);
        let follows = mesh
            .vert_properties()
            .chunks(6)
            .all(|v| (0..3).all(|i| (v[3 + i] - v[i]).abs() < 1e-9));
        assert_eq!(follows, flag);
    }
}

#[test]
fn run_decoders_return_false_out_of_range() {
    let m = Manifold::cube(1.0, 1.0, 1.0, true).to_meshgl64();
    let past_end = m.num_run() + 500;
    assert!(!m.backside(past_end));
    assert!(!m.has_normals(past_end));
}

// ── Generic batch boolean ───────────────────────────────────────────────

#[test]
fn batch_boolean_intersects_offset_cubes() {
    // Three 2-cubes centered at the origin, shifted along x by 0, 0.5 and 1.
    // They overlap on x in [0, 1], leaving a 1 x 2 x 2 slab.
    let cubes: Vec<Manifold> = [0.0, 0.5, 1.0]
        .iter()
        .map(|dx| Manifold::cube(2.0, 2.0, 2.0, true).translate(*dx, 0.0, 0.0))
        .collect();
    let result = Manifold::batch_boolean(&cubes, OpType::Intersect);
    assert_relative_eq!(result.volume(), 4.0, epsilon = 0.01);
}

#[test]
fn batch_boolean_empty_input() {
    let result = Manifold::batch_boolean(&[], OpType::Intersect);
    assert!(result.is_empty());
}

#[test]
fn cross_section_batch_boolean_intersects_offset_squares() {
    // Same construction in 2D: overlap is x in [0, 1], y in [-1, 1].
    let squares: Vec<CrossSection> = [0.0, 0.5, 1.0]
        .iter()
        .map(|dx| CrossSection::square(2.0, 2.0, true).translate(*dx, 0.0))
        .collect();
    let result = CrossSection::batch_boolean(&squares, OpType::Intersect);
    assert_relative_eq!(result.area(), 2.0, epsilon = 0.01);
}

// ── Tolerance and property vertices ─────────────────────────────────────

#[test]
fn num_prop_vert_counts_property_vertices() {
    let cube = Manifold::cube(2.0, 2.0, 2.0, true);
    assert_eq!(cube.num_prop_vert(), cube.num_vert());
}

// ── Out-of-range input (rejected upstream since manifold3d v3.5.5) ──────
//
// These reach C++ from safe Rust: the wrappers pass indices through and rely
// on the kernel to validate them. Before v3.5.5 each one read or wrote out of
// bounds.

#[test]
fn meshgl_merge_with_out_of_range_merge_index_is_a_noop() {
    let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mesh = MeshGL::new_with_options(
        &verts,
        3,
        &[0, 1, 2],
        MeshGLOptions::new().merge_vertices(&[99], &[0]),
    )
    .unwrap();
    let merged = mesh.merge(0.0);
    assert_eq!(merged.merge_from_vert(), vec![99]);
    assert_eq!(merged.merge_to_vert(), vec![0]);
}

#[test]
fn meshgl_merge_with_out_of_range_tri_index_is_a_noop() {
    let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mesh = MeshGL::new(&verts, 3, &[0, 1, 99]).unwrap();
    let merged = mesh.merge(0.0);
    assert_eq!(merged.tri_verts(), vec![0, 1, 99]);
    assert!(merged.merge_from_vert().is_empty());
}

#[test]
fn meshgl64_merge_with_out_of_range_merge_index_is_a_noop() {
    let verts = [0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mesh = MeshGL64::new_with_options(
        &verts,
        3,
        &[0, 1, 2],
        MeshGL64Options::new().merge_vertices(&[0], &[99]),
    )
    .unwrap();
    let merged = mesh.merge(0.0);
    assert_eq!(merged.merge_from_vert(), vec![0]);
    assert_eq!(merged.merge_to_vert(), vec![99]);
}

#[test]
fn smooth_by_normals_treats_channels_past_num_prop_as_missing() {
    let cube = Manifold::cube(1.0, 1.0, 1.0, true);
    assert_eq!(cube.num_prop(), 0);
    let smoothed = cube.smooth_by_normals();
    assert!(smoothed.status().is_ok());
    assert!(!smoothed.is_empty());
}

// ── upstream 4.0 additions ──────────────────────────────────────────

#[test]
fn winding_number_inside_and_outside() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    assert_eq!(cube.winding_number([0.0, 0.0, 0.0]), 1);
    assert_eq!(cube.winding_number([20.0, 0.0, 0.0]), 0);
    assert_eq!(cube.winding_number([4.9, 4.9, 4.9]), 1);
}

#[test]
fn primitives_share_original_id_zero() {
    // In upstream 4.0, primitives start with original ID 0, so their
    // faces can merge across inputs. as_original(-1) asks for a unique ID.
    let cube = Manifold::cube(2.0, 2.0, 2.0, true);
    assert_eq!(cube.original_id(), 0);
    assert_eq!(Manifold::sphere(0.8, 16).original_id(), 0);
}

#[test]
fn as_original_takes_an_id() {
    let cube = Manifold::cube(10.0, 10.0, 10.0, true);
    let fresh = cube.as_original(-1);
    assert!(fresh.original_id() > 0);
    let shared = cube.as_original(0);
    assert_eq!(shared.original_id(), 0);
}

#[test]
fn precision_follows_the_input_data() {
    let f32_eps = f64::from(f32::EPSILON);
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    assert_eq!(cube.precision(), f32_eps);

    let (verts, n_props, indices) = cube.to_mesh_f64();
    let from64 = Manifold::from_mesh_f64(&verts, n_props, &indices).unwrap();
    assert_eq!(from64.precision(), Manifold::MIN_RELATIVE_PRECISION);

    let (verts, n_props, indices) = cube.to_mesh_f32();
    let from32 = Manifold::from_mesh_f32(&verts, n_props, &indices).unwrap();
    assert_eq!(from32.precision(), f32_eps);

    // A boolean takes the smallest precision of its non-empty inputs, and a
    // transform keeps its input's.
    let sum = &from64 + &cube.translate(0.5, 0.0, 0.0);
    assert_eq!(sum.precision(), Manifold::MIN_RELATIVE_PRECISION);
    assert_eq!(
        from64.translate(1.0, 2.0, 3.0).precision(),
        Manifold::MIN_RELATIVE_PRECISION
    );

    // epsilon is precision times the bounding box scale, and -1 when empty.
    assert!(cube.epsilon() > 0.0);
    assert_eq!(Manifold::empty().epsilon(), -1.0);
}

#[test]
fn with_precision_clamps_and_replaces_defaults() {
    let f32_eps = f64::from(f32::EPSILON);
    let cube = Manifold::cube(1.0, 1.0, 1.0, false);
    assert_eq!(cube.with_precision(1e-9).precision(), 1e-9);
    assert_eq!(
        cube.with_precision(1e-20).precision(),
        Manifold::MIN_RELATIVE_PRECISION
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let fine = cube.with_precision(Manifold::MIN_RELATIVE_PRECISION);
        assert_eq!(fine.with_precision(bad).precision(), f32_eps, "{bad}");
    }
    // The original is unchanged.
    assert_eq!(cube.precision(), f32_eps);
}

#[test]
fn remove_degenerates_collapses_a_redundant_vertex() {
    // A tetrahedron with an extra vertex 4 at the midpoint of edge 0-1. It
    // splits the two faces that share that edge, so the mesh has 6
    // triangles for the same shape. The constructor keeps them.
    #[rustfmt::skip]
    let verts: [f64; 15] = [
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.5, 0.0, 0.0, // midpoint of 0-1
    ];
    #[rustfmt::skip]
    let tris: [u64; 18] = [
        0, 2, 4,  4, 2, 1, // bottom, split at 4
        0, 4, 3,  4, 1, 3, // front, split at 4
        1, 2, 3,
        0, 3, 2,
    ];
    let m = Manifold::from_mesh_f64(&verts, 3, &tris).unwrap();
    assert!(m.status().is_ok());
    assert_eq!(m.num_tri(), 6);
    let cleaned = m.remove_degenerates();
    assert!(cleaned.status().is_ok());
    assert_relative_eq!(cleaned.volume(), m.volume(), epsilon = 1e-12);
    assert_relative_eq!(cleaned.volume(), 1.0 / 6.0, epsilon = 1e-12);
    assert_eq!(cleaned.num_tri(), 4);
}

#[test]
fn mesh_constructor_keeps_a_zero_area_triangle() {
    // A tetrahedron whose bottom face is split at vertex 4, the midpoint of
    // edge 0-1, with a zero-area sliver (0, 4, 1) closing the gap against
    // the unsplit front face.
    #[rustfmt::skip]
    let verts: [f64; 15] = [
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.5, 0.0, 0.0,
    ];
    #[rustfmt::skip]
    let tris: [u64; 18] = [
        0, 2, 4,  4, 2, 1, // bottom, split at 4
        0, 4, 1,           // zero-area sliver
        0, 1, 3,           // front, unsplit
        1, 2, 3,
        0, 3, 2,
    ];
    let m = Manifold::from_mesh_f64(&verts, 3, &tris).unwrap();
    assert!(m.status().is_ok());
    assert_eq!(m.num_tri(), 6);
    let cleaned = m.remove_degenerates();
    assert_eq!(cleaned.num_tri(), 4);
    assert_relative_eq!(cleaned.volume(), 1.0 / 6.0, epsilon = 1e-12);
}

#[test]
fn warp_batch_matches_warp() {
    let shape = &Manifold::cube(2.0, 2.0, 2.0, true) + &Manifold::sphere(1.2, 24);
    let volume = shape.volume();
    let f = |x: f64, y: f64, z: f64| [x * 1.5 + 1.0, y - z * 0.25, z * 2.0];
    let per_point = shape.warp(f);
    let mut calls = 0;
    let mut seen = 0;
    let batch = shape.warp_batch(|pts| {
        calls += 1;
        seen = pts.len();
        for p in pts.iter_mut() {
            *p = f(p[0], p[1], p[2]);
        }
    });
    assert_eq!(calls, 1);
    assert_eq!(seen, shape.num_vert());
    assert_eq!(batch.to_mesh_f64(), per_point.to_mesh_f64());
    // The input is untouched.
    assert_eq!(shape.volume(), volume);
}

#[test]
fn warp_batch_on_empty_and_errored_inputs() {
    let mut calls = 0;
    let empty = Manifold::empty().warp_batch(|pts| {
        calls += 1;
        assert!(pts.is_empty());
    });
    assert!(empty.is_empty());
    // Upstream runs the callback exactly once for any manifold without an
    // error, empty included.
    assert_eq!(calls, 1);

    // A non-finite warp gives an errored manifold, and warping that again
    // skips the closure and keeps the error.
    let bad = Manifold::cube(1.0, 1.0, 1.0, false).warp(|_, _, _| [f64::NAN; 3]);
    assert!(bad.status().is_err());
    let mut called = false;
    let out = bad.warp_batch(|_| called = true);
    assert!(!called);
    assert!(out.status().is_err());
}

#[test]
fn warp_batch_non_finite_gives_empty_error() {
    let out = Manifold::cube(1.0, 1.0, 1.0, false).warp_batch(|pts| pts[0][0] = f64::NAN);
    assert!(out.is_empty());
    assert!(matches!(
        out.status(),
        Err(manifold3d::CsgError::ManifoldStatus(
            manifold3d_sys::ManifoldError::NonFiniteVertex
        ))
    ));
}

#[test]
#[should_panic(expected = "boom in warp_batch")]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn warp_batch_resumes_a_panic() {
    let _ = Manifold::cube(1.0, 1.0, 1.0, false).warp_batch(|_| panic!("boom in warp_batch"));
}

#[test]
fn cross_section_warp_batch_matches_warp() {
    let cs = &CrossSection::square(2.0, 2.0, true) - &CrossSection::circle(0.5, 16);
    let f = |x: f64, y: f64| [x * 2.0 + 0.5, y - x * 0.1];
    let per_point = cs.warp(f);
    let mut calls = 0;
    let batch = cs.warp_batch(|pts| {
        calls += 1;
        for p in pts.iter_mut() {
            *p = f(p[0], p[1]);
        }
    });
    assert_eq!(calls, 1);
    assert_eq!(batch.to_polygons(), per_point.to_polygons());
    assert_relative_eq!(batch.area(), cs.area() * 2.0, epsilon = 1e-9);
}

#[test]
#[should_panic(expected = "boom in cs warp_batch")]
#[cfg_attr(
    panic = "abort",
    ignore = "needs unwinding: with panic=abort a panic ends the process"
)]
fn cross_section_warp_batch_resumes_a_panic() {
    let _ = CrossSection::square(1.0, 1.0, false).warp_batch(|_| panic!("boom in cs warp_batch"));
}

#[test]
fn hull_pts_non_finite_gives_non_finite_vertex() {
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, f64::NAN],
    ];
    let hull = Manifold::hull_pts(&pts);
    assert!(hull.is_empty());
    assert!(matches!(
        hull.status(),
        Err(manifold3d::CsgError::ManifoldStatus(
            manifold3d_sys::ManifoldError::NonFiniteVertex
        ))
    ));
}

#[test]
fn error_display_uses_upstream_text() {
    let err = manifold3d::CsgError::ManifoldStatus(manifold3d_sys::ManifoldError::NotManifold);
    assert_eq!(
        err.to_string(),
        "manifold3d status NotManifold: Not manifold"
    );
}

#[test]
fn empty_profiles_give_empty_without_error() {
    let empty = CrossSection::empty();
    let ex = Manifold::extrude(&empty, 1.0);
    assert!(ex.is_empty());
    assert!(ex.status().is_ok());
    let rev = Manifold::revolve(&empty, 16, 360.0);
    assert!(rev.is_empty());
    assert!(rev.status().is_ok());
    let trimmed = Manifold::empty().trim_by_plane([0.0, 0.0, 1.0], 0.0);
    assert!(trimmed.is_empty());
    assert!(trimmed.status().is_ok());
}

#[test]
fn meshgl64_merge_tolerance_welds_nearby_open_edge_verts() {
    // Two triangles sharing an edge, but with the second triangle's copies of
    // the shared verts 1e-3 away, so the edge is open in two places.
    #[rustfmt::skip]
    let verts = [
        0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // tri 0
        1.0, 1e-3, 0.0, 0.0, 1.0 + 1e-3, 0.0, 1.0, 1.0, 0.0, // tri 1
    ];
    let mesh = MeshGL64::new(&verts, 3, &[0, 1, 2, 3, 5, 4]).unwrap();
    let tight = mesh.merge(0.0);
    assert!(
        tight.merge_from_vert().is_empty(),
        "1e-3 is far beyond the baseline tolerance"
    );
    let loose = mesh.merge(1e-2);
    assert_eq!(loose.merge_from_vert().len(), 2);
    assert_eq!(loose.merge_from_vert().len(), loose.merge_to_vert().len());
}

#[test]
fn meshgl_face_id_is_empty_without_input_face_ids() {
    // Upstream no longer fills faceID from its coplanar-face calculation.
    let m = Manifold::cube(2.0, 2.0, 2.0, true).to_meshgl();
    assert!(m.face_id().is_empty());
}

#[test]
fn reflection_with_underflowing_determinant_keeps_orientation() {
    // The determinant of this transform underflows to zero, so manifold
    // finds the reflection by rescaling each column with frexp/scalbn
    // and keeps the triangles outward. Measure the volume after scaling
    // the vertices back up, since at 1e-110 it underflows too.
    let s = 1e-110;
    let m = Manifold::cube(2.0, 3.0, 4.0, false).scale(s, s, -s);
    let (verts, n_props, tris) = m.to_mesh_f64();
    let p = |i: u64| {
        let i = i as usize * n_props;
        [verts[i] / s, verts[i + 1] / s, verts[i + 2] / s]
    };
    let mut volume = 0.0;
    for t in tris.chunks(3) {
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
    }
    assert_relative_eq!(volume, 24.0, epsilon = 1e-9);
}

// The crates carry manifold's version, so the library linked here must
// report the same numbers as this crate's own version.
#[test]
fn manifold_version_matches_the_crate() {
    let crate_version = [
        env!("CARGO_PKG_VERSION_MAJOR"),
        env!("CARGO_PKG_VERSION_MINOR"),
        env!("CARGO_PKG_VERSION_PATCH"),
    ]
    .map(|n| n.parse::<i32>().unwrap());
    assert_eq!(
        manifold3d::manifold_version(),
        crate_version,
        "the linked manifold's version (left) differs from this crate's (right). \
         scripts/set_version.py at the repo root sets both"
    );
}
