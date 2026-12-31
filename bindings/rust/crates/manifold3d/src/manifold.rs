//! Safe wrapper around a manifold3d Manifold object (3D solid).
//!
//! [`Manifold`] wraps the manifold3d C library with a safe Rust API. It
//! implements `Drop` for automatic memory management and provides operator
//! overloads for the three Boolean operations:
//!
//! - `a - b` → difference (subtract b from a)
//! - `a + b` → union
//! - `a ^ b` → intersection (`BitXor`, since `&` is borrowed-ref in Rust)
//!
//! # Example
//!
//! ```
//! use manifold3d::Manifold;
//!
//! let cube = Manifold::cube(10.0, 10.0, 10.0, true);
//! let hole = Manifold::cylinder(20.0, 3.0, 3.0, 32, false).translate(0.0, 0.0, -10.0);
//! let result = &cube - &hole;
//! assert!(result.volume() < cube.volume());
//! ```

use crate::owned;
use manifold3d_sys::*;
use std::ops;
use std::sync::Mutex;

use crate::bounding_box::BoundingBox;
use crate::cross_section::{CrossSection, FillRule};
use crate::mesh::{MeshGL, MeshGL64};
use crate::quality::CircularQuality;
use crate::types::{
    BatchContext, CsgError, OpType, PanicPayload, batch_trampoline, store_panic, take_stored_panic,
};

/// A safe wrapper around a manifold3d Manifold object.
///
/// Represents a closed, manifold 3D solid suitable for Boolean operations.
/// Memory is automatically freed when the value is dropped.
///
/// See the [upstream `Manifold` docs](https://elalish.github.io/manifold/docs/html/classmanifold_1_1_manifold.html)
/// for details on the underlying algorithms and parameter semantics.
pub struct Manifold {
    pub(crate) ptr: *mut ManifoldManifold,
}

impl std::fmt::Debug for Manifold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Manifold")
            .field("ptr", &self.ptr)
            .finish_non_exhaustive()
    }
}

// SAFETY: Single-ownership transfer across threads is sound — ManifoldManifold
// is an owned heap allocation with no thread-local state. All operations that
// produce new geometry return new allocations.
unsafe impl Send for Manifold {}

// SAFETY: The C++ Manifold class synchronizes lazy CSG tree evaluation, so
// concurrent const access (volume, num_vert, etc.) from multiple threads is safe.
// On wasm32-unknown-unknown those locks are no-ops, and the sys build script
// rejects the `atomics` target feature, so no second thread can exist.
unsafe impl Sync for Manifold {}

impl Clone for Manifold {
    /// Clone via `manifold_copy`, producing a new independent C-side handle.
    fn clone(&self) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_copy(self.ptr) })
    }
}

impl Drop for Manifold {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: self.ptr came from a manifold_* constructor and is freed
            // only here (Drop runs once).
            unsafe { manifold_delete_manifold(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl Default for Manifold {
    fn default() -> Self {
        Self::empty()
    }
}

impl Manifold {
    /// The finest relative precision a manifold can have, `1e-12`. A
    /// manifold built from a [`MeshGL64`] gets it. See
    /// [`precision`](Self::precision).
    pub const MIN_RELATIVE_PRECISION: f64 = manifold3d_sys::MANIFOLD_MIN_RELATIVE_PRECISION;

    /// Take ownership of a manifold handle a `manifold_*` call just returned.
    ///
    /// Nearly every operation that returns a new manifold ends here, so the
    /// null check (see [`owned`]) lives in one place. The caller keeps its own
    /// `unsafe` block for the call itself, since only it can justify the
    /// arguments.
    fn from_handle(ptr: *mut ManifoldManifold) -> Self {
        Self { ptr: owned(ptr) }
    }

    // ── Construction from raw mesh data ─────────────────────────────

    /// Create a Manifold from f64 vertex data and u64 triangle indices.
    ///
    /// This uses MeshGL64 internally for full f64 precision — no f32
    /// round-trip that would destroy sub-mm features at large coordinates.
    /// The result's relative [`precision`](Self::precision) is
    /// [`MIN_RELATIVE_PRECISION`](Self::MIN_RELATIVE_PRECISION). Degenerate
    /// triangles and redundant coplanar vertices are kept: see
    /// [`remove_degenerates`](Self::remove_degenerates).
    ///
    /// # Arguments
    ///
    /// * `vert_props` - flat f64 array of vertex properties, `n_props` values
    ///   per vertex (minimum 3 for x, y, z)
    /// * `n_props` - number of properties per vertex (>= 3)
    /// * `tri_indices` - flat u64 array, 3 vertex indices per triangle
    ///
    /// # Errors
    ///
    /// Returns `CsgError::InvalidInput` if the mesh buffers have invalid
    /// shape, or `CsgError::ManifoldStatus` if the mesh is invalid.
    pub fn from_mesh_f64(
        vert_props: &[f64],
        n_props: usize,
        tri_indices: &[u64],
    ) -> Result<Self, CsgError> {
        let meshgl = MeshGL64::new(vert_props, n_props, tri_indices)?;
        Self::from_meshgl64(&meshgl)
    }

    /// Create a Manifold from a [`MeshGL64`] container.
    ///
    /// Use this when the mesh was constructed with metadata via
    /// [`MeshGL64::new_with_options`].
    ///
    /// # Errors
    ///
    /// Returns `CsgError::ManifoldStatus` if the mesh is invalid.
    pub fn from_meshgl64(meshgl: &MeshGL64) -> Result<Self, CsgError> {
        Self::from_meshgl64_impl(meshgl, std::ptr::null_mut())
    }

    /// Create a Manifold from a [`MeshGL64`] container, reporting progress and
    /// observing cancellation through an
    /// [`ExecutionContext`](crate::ExecutionContext).
    ///
    /// Like [`from_meshgl64`](Self::from_meshgl64) but the ingest runs on `ctx`
    /// directly. Added upstream in v3.5.1.
    ///
    /// # Errors
    ///
    /// Returns `CsgError::ManifoldStatus` if the mesh is invalid.
    pub fn from_meshgl64_with_context(
        ctx: &crate::ExecutionContext,
        meshgl: &MeshGL64,
    ) -> Result<Self, CsgError> {
        Self::from_meshgl64_impl(meshgl, ctx.as_ptr())
    }

    /// Shared body for [`from_meshgl64`](Self::from_meshgl64) /
    /// [`from_meshgl64_with_context`](Self::from_meshgl64_with_context).
    fn from_meshgl64_impl(
        meshgl: &MeshGL64,
        ec: *mut ManifoldExecutionContext,
    ) -> Result<Self, CsgError> {
        let manifold = if ec.is_null() {
            // SAFETY: meshgl.ptr is valid (invariant), and the call returns a new handle.
            owned(unsafe { manifold_of_meshgl64(meshgl.ptr) })
        } else {
            // SAFETY: meshgl.ptr is valid, ec is a valid context borrowed for the
            // call, and the call returns a new handle.
            owned(unsafe { manifold_execution_context_of_meshgl64(ec, meshgl.ptr) })
        };

        // SAFETY: manifold is valid. Read-only status query.
        let status = unsafe { manifold_status(manifold) };
        if let Err(err) = CsgError::from_status(status) {
            // SAFETY: manifold is valid. Frees the allocation on error path.
            unsafe { manifold_delete_manifold(manifold) };
            return Err(err);
        }

        Ok(Self { ptr: manifold })
    }

    /// Create a Manifold from f32 vertex data and u32 triangle indices.
    ///
    /// Uses MeshGL (f32) internally. Prefer [`from_mesh_f64`](Self::from_mesh_f64)
    /// for precision-sensitive work. The result's relative
    /// [`precision`](Self::precision) is `f32::EPSILON`, so later booleans
    /// treat faces within about `1.2e-7` of the bounding box scale as
    /// coplanar.
    pub fn from_mesh_f32(
        vert_props: &[f32],
        n_props: usize,
        tri_indices: &[u32],
    ) -> Result<Self, CsgError> {
        let meshgl = MeshGL::new(vert_props, n_props, tri_indices)?;
        Self::from_meshgl(&meshgl)
    }

    /// Create a Manifold from a [`MeshGL`] container.
    ///
    /// Use this when the mesh was constructed with metadata via
    /// [`MeshGL::new_with_options`].
    ///
    /// # Errors
    ///
    /// Returns `CsgError::ManifoldStatus` if the mesh is invalid.
    pub fn from_meshgl(meshgl: &MeshGL) -> Result<Self, CsgError> {
        Self::from_meshgl_impl(meshgl, std::ptr::null_mut())
    }

    /// Create a Manifold from a [`MeshGL`] container, reporting progress and
    /// observing cancellation through an
    /// [`ExecutionContext`](crate::ExecutionContext).
    ///
    /// Like [`from_meshgl`](Self::from_meshgl) but the ingest runs on `ctx`
    /// directly. Added upstream in v3.5.1.
    ///
    /// # Errors
    ///
    /// Returns `CsgError::ManifoldStatus` if the mesh is invalid.
    pub fn from_meshgl_with_context(
        ctx: &crate::ExecutionContext,
        meshgl: &MeshGL,
    ) -> Result<Self, CsgError> {
        Self::from_meshgl_impl(meshgl, ctx.as_ptr())
    }

    /// Shared body for [`from_meshgl`](Self::from_meshgl) /
    /// [`from_meshgl_with_context`](Self::from_meshgl_with_context).
    fn from_meshgl_impl(
        meshgl: &MeshGL,
        ec: *mut ManifoldExecutionContext,
    ) -> Result<Self, CsgError> {
        let manifold = if ec.is_null() {
            // SAFETY: meshgl.ptr is valid (invariant), and the call returns a new handle.
            owned(unsafe { manifold_of_meshgl(meshgl.ptr) })
        } else {
            // SAFETY: meshgl.ptr is valid, ec is a valid context borrowed for the
            // call, and the call returns a new handle.
            owned(unsafe { manifold_execution_context_of_meshgl(ec, meshgl.ptr) })
        };

        // SAFETY: manifold is valid. Read-only status query.
        let status = unsafe { manifold_status(manifold) };
        if let Err(err) = CsgError::from_status(status) {
            // SAFETY: manifold is valid. Frees the allocation on error path.
            unsafe { manifold_delete_manifold(manifold) };
            return Err(err);
        }

        Ok(Self { ptr: manifold })
    }

    /// Extract mesh data as f64 vertex properties and u64 triangle indices.
    ///
    /// Returns the full [`MeshGL64`] container, including run metadata, face
    /// IDs, merge vectors, and tangents when present.
    #[must_use]
    pub fn to_meshgl64(&self) -> MeshGL64 {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        let meshgl = owned(unsafe { manifold_get_meshgl64(self.ptr) });

        MeshGL64 { ptr: meshgl }
    }

    /// Extract mesh data as f64 vertex properties and u64 triangle indices.
    ///
    /// Returns `(vert_props, n_props, tri_indices)`.
    #[must_use]
    pub fn to_mesh_f64(&self) -> (Vec<f64>, usize, Vec<u64>) {
        let meshgl = self.to_meshgl64();
        let n_verts = meshgl.num_vert();
        let n_tris = meshgl.num_tri();
        let n_props = meshgl.num_prop();
        let vp_buf = meshgl.vert_properties();
        let tri_buf = meshgl.tri_verts();

        debug_assert_eq!(vp_buf.len(), n_verts * n_props);
        debug_assert_eq!(tri_buf.len(), n_tris * 3);

        (vp_buf, n_props, tri_buf)
    }

    /// Extract mesh data as f32 vertex properties and u32 triangle indices.
    ///
    /// Returns the full [`MeshGL`] container, including run metadata, face IDs,
    /// merge vectors, and tangents when present.
    ///
    /// **Lossy.** The kernel holds geometry in f64; this narrows every
    /// coordinate to f32 on the way out, which costs sub-mm detail at large
    /// coordinates. Prefer [`to_meshgl64`](Self::to_meshgl64) unless a
    /// downstream consumer (GPU buffer, f32 file format) requires f32.
    #[must_use]
    pub fn to_meshgl(&self) -> MeshGL {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        let meshgl = owned(unsafe { manifold_get_meshgl(self.ptr) });

        MeshGL { ptr: meshgl }
    }

    /// Extract mesh data as f32 vertex properties and u32 triangle indices.
    ///
    /// **Lossy.** The kernel holds geometry in f64; this narrows every
    /// coordinate to f32 on the way out, which costs sub-mm detail at large
    /// coordinates. Prefer [`to_mesh_f64`](Self::to_mesh_f64) unless a
    /// downstream consumer (GPU buffer, f32 file format) requires f32.
    ///
    /// Returns `(vert_props, n_props, tri_indices)`.
    #[must_use]
    pub fn to_mesh_f32(&self) -> (Vec<f32>, usize, Vec<u32>) {
        let meshgl = self.to_meshgl();
        let n_verts = meshgl.num_vert();
        let n_tris = meshgl.num_tri();
        let n_props = meshgl.num_prop();
        let vp_buf = meshgl.vert_properties();
        let tri_buf = meshgl.tri_verts();

        debug_assert_eq!(vp_buf.len(), n_verts * n_props);
        debug_assert_eq!(tri_buf.len(), n_tris * 3);

        (vp_buf, n_props, tri_buf)
    }

    // ── Primitive constructors ──────────────────────────────────────

    /// Axis-aligned box with dimensions `(x, y, z)`.
    ///
    /// If `center` is true, centered at the origin. Otherwise the corner
    /// is at the origin and the box spans `[0, x] × [0, y] × [0, z]`.
    #[must_use]
    pub fn cube(x: f64, y: f64, z: f64, center: bool) -> Self {
        // SAFETY: takes plain values and returns a new handle.
        Self::from_handle(unsafe { manifold_cube(x, y, z, i32::from(center)) })
    }

    /// Cylinder along Z axis.
    ///
    /// If `center` is true, centered at the origin. Otherwise the base
    /// is at z=0 and spans `[0, height]`.
    ///
    /// `quality` is a [`CircularQuality`] or a plain segment count (`0` for
    /// the default quality).
    #[must_use]
    pub fn cylinder(
        height: f64,
        radius_low: f64,
        radius_high: f64,
        quality: impl Into<CircularQuality>,
        center: bool,
    ) -> Self {
        let q = quality.into().to_sys();
        // SAFETY: &q is valid for the call, and the call returns a new handle.
        Self::from_handle(unsafe {
            manifold_cylinder(height, radius_low, radius_high, &q, i32::from(center))
        })
    }

    /// Sphere centred at the origin.
    ///
    /// `quality` is a [`CircularQuality`] or a plain segment count (`0` for
    /// the default quality).
    #[must_use]
    pub fn sphere(radius: f64, quality: impl Into<CircularQuality>) -> Self {
        let q = quality.into().to_sys();
        // SAFETY: &q is valid for the call, and the call returns a new handle.
        Self::from_handle(unsafe { manifold_sphere(radius, &q) })
    }

    /// Empty manifold (identity for union).
    #[must_use]
    pub fn empty() -> Self {
        // SAFETY: takes no arguments and returns a new handle.
        Self::from_handle(unsafe { manifold_empty() })
    }

    // ── Transforms ──────────────────────────────────────────────────

    /// Translate by (x, y, z). Returns a new Manifold.
    #[must_use]
    pub fn translate(&self, x: f64, y: f64, z: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_translate(self.ptr, x, y, z) })
    }

    /// Scale by (x, y, z). Returns a new Manifold.
    #[must_use]
    pub fn scale(&self, x: f64, y: f64, z: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_scale(self.ptr, x, y, z) })
    }

    /// Rotate by Euler angles (degrees), applied in z-y'-x" order.
    /// Multiples of 90deg use exact arithmetic internally.
    #[must_use]
    pub fn rotate(&self, x_deg: f64, y_deg: f64, z_deg: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_rotate(self.ptr, x_deg, y_deg, z_deg) })
    }

    /// Apply a 4x3 affine transformation (column-major).
    ///
    /// The 12 values represent:
    /// ```text
    /// | m[0] m[3] m[6] m[9]  |     col1 = X basis
    /// | m[1] m[4] m[7] m[10] |     col2 = Y basis
    /// | m[2] m[5] m[8] m[11] |     col3 = Z basis
    ///                               col4 = translation
    /// ```
    #[must_use]
    pub fn transform(&self, m: &[f64; 12]) -> Self {
        // SAFETY: the input handles are valid (invariant), and the call returns a new handle.
        let ptr = owned(unsafe {
            manifold_transform(
                self.ptr, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11],
            )
        });
        Self { ptr }
    }

    // ── Plane operations ────────────────────────────────────────────

    /// Split into two halves along a plane.
    ///
    /// The plane is `dot(normalize(normal), point) = offset`: the length of
    /// `normal` does not matter, and `offset` is the plane's distance from
    /// the origin along it. Returns `(positive_half, negative_half)`. A zero or non-finite normal,
    /// or a non-finite offset, gives two invalid manifolds.
    #[must_use]
    pub fn split_by_plane(&self, normal: [f64; 3], offset: f64) -> (Self, Self) {
        // SAFETY: self.ptr is valid (invariant). The call returns two new
        // handles.
        let pair =
            unsafe { manifold_split_by_plane(self.ptr, normal[0], normal[1], normal[2], offset) };
        (
            Self::from_handle(pair.first),
            Self::from_handle(pair.second),
        )
    }

    /// Trim to one side of a plane, keeping the positive half. The plane is
    /// as in [`split_by_plane`](Self::split_by_plane).
    ///
    /// A zero or non-finite normal, or a non-finite offset, gives an invalid
    /// manifold. An empty manifold with a valid plane trims to an empty one
    /// with no error.
    #[must_use]
    pub fn trim_by_plane(&self, normal: [f64; 3], offset: f64) -> Self {
        // SAFETY: the input handles are valid (invariant), and the call returns a new handle.
        let ptr = owned(unsafe {
            manifold_trim_by_plane(self.ptr, normal[0], normal[1], normal[2], offset)
        });
        Self { ptr }
    }

    // ── Slicing (3D → 2D) ──────────────────────────────────────────

    /// Slice at a given Z height, returning 2D polygon contours.
    ///
    /// Returns a list of polygon rings (each ring is a list of `[x, y]` points).
    #[must_use]
    pub fn slice_at_z(&self, height: f64) -> Vec<Vec<[f64; 2]>> {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        let poly_ptr = owned(unsafe { manifold_slice(self.ptr, height) });

        let result = read_polygons(poly_ptr);

        // SAFETY: poly_ptr is valid and no longer needed.
        unsafe { manifold_delete_polygons(poly_ptr) };
        result
    }

    /// Slice at a given Z height, returning a [`CrossSection`] object.
    ///
    /// The cross-section can be offset, extruded, and boolean'd in 2D.
    ///
    /// Uses the upstream default [`FillRule::Positive`], which treats
    /// positively oriented contours as filled regions and negatively oriented
    /// contours as holes. For other winding semantics (e.g. slices whose
    /// contour orientation you don't control), use
    /// [`slice_to_cross_section_with_fill_rule`](Self::slice_to_cross_section_with_fill_rule).
    #[must_use]
    pub fn slice_to_cross_section(&self, height: f64) -> CrossSection {
        self.slice_to_cross_section_with_fill_rule(height, FillRule::Positive)
    }

    /// Slice at a given Z height with a specified fill rule, returning a
    /// [`CrossSection`] object.
    ///
    /// The fill rule determines how the sliced contours are interpreted into
    /// filled regions. See [`FillRule`] for details.
    #[must_use]
    pub fn slice_to_cross_section_with_fill_rule(
        &self,
        height: f64,
        fill_rule: FillRule,
    ) -> CrossSection {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        let poly_ptr = owned(unsafe { manifold_slice(self.ptr, height) });

        let ctor = fill_rule.polygons_ctor();
        // SAFETY: poly_ptr is valid until it is deleted below, and ctor returns
        // a new handle.
        let cs_ptr = owned(unsafe { ctor(poly_ptr) });
        // SAFETY: poly_ptr is valid and no longer needed.
        unsafe { manifold_delete_polygons(poly_ptr) };
        CrossSection { ptr: cs_ptr }
    }

    /// Extrude a [`CrossSection`] into a 3D manifold along the Z axis.
    ///
    /// The result spans `z ∈ [0, height]`.
    #[must_use]
    pub fn extrude(cross_section: &CrossSection, height: f64) -> Self {
        // First convert cross-section to polygons (manifold_extrude takes polygons).
        // SAFETY: cross_section.ptr is valid for the call, and the call returns a new handle.
        let poly_ptr = owned(unsafe { manifold_cross_section_to_polygons(cross_section.ptr) });

        // SAFETY: the input handles are valid (invariant), and the call returns a new handle.
        let ptr = owned(unsafe { manifold_extrude(poly_ptr, height, 0, 0.0, 1.0, 1.0) });

        // SAFETY: poly_ptr is valid and no longer needed.
        unsafe { manifold_delete_polygons(poly_ptr) };

        Self { ptr }
    }

    // ── Batch operations ────────────────────────────────────────────

    /// Batch union: combine multiple manifolds in a single operation.
    #[must_use]
    pub fn batch_union(manifolds: &[Self]) -> Self {
        Self::batch_boolean(manifolds, OpType::Add)
    }

    /// Batch difference: subtract all subsequent manifolds from the first.
    #[must_use]
    pub fn batch_difference(manifolds: &[Self]) -> Self {
        Self::batch_boolean(manifolds, OpType::Subtract)
    }

    /// Batch boolean: apply `op` across multiple manifolds in one operation.
    ///
    /// Prefer [`batch_union`](Self::batch_union) or
    /// [`batch_difference`](Self::batch_difference) for readability. This is
    /// the way to reach [`OpType::Intersect`] in batch, and the one to use
    /// when the operation is chosen at runtime.
    #[must_use]
    pub fn batch_boolean(manifolds: &[Self], op: OpType) -> Self {
        if manifolds.is_empty() {
            return Self::empty();
        }

        // SAFETY: takes no arguments and returns a new handle.
        let vec_ptr = owned(unsafe { manifold_manifold_empty_vec() });

        for m in manifolds {
            // SAFETY: vec_ptr and m.ptr are valid. push_back copies the
            // manifold into the vector, so m keeps its own handle.
            unsafe { manifold_manifold_vec_push_back(vec_ptr, m.ptr) };
        }

        // SAFETY: vec_ptr is valid until it is deleted below, and the call
        // returns a new handle.
        let result_ptr = owned(unsafe { manifold_batch_boolean(vec_ptr, op.to_ffi()) });

        // SAFETY: vec_ptr is valid and no longer needed.
        unsafe { manifold_delete_manifold_vec(vec_ptr) };

        Self { ptr: result_ptr }
    }

    // ── Queries ─────────────────────────────────────────────────────

    /// Whether the manifold is empty (has no triangles).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_is_empty(self.ptr) != 0 }
    }

    /// Enclosed volume.
    #[must_use]
    pub fn volume(&self) -> f64 {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_volume(self.ptr) }
    }

    /// Centroid of the volume, which is the center of mass if the density is
    /// even. Returns `None` if the manifold is empty or has no volume beyond
    /// rounding error.
    #[must_use]
    pub fn centroid(&self) -> Option<[f64; 3]> {
        // SAFETY: self.ptr is valid (invariant).
        let v = unsafe { manifold_centroid(self.ptr) };
        (!v.x.is_nan()).then_some([v.x, v.y, v.z])
    }

    /// Total surface area.
    #[must_use]
    pub fn surface_area(&self) -> f64 {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_surface_area(self.ptr) }
    }

    /// Number of vertices.
    #[must_use]
    pub fn num_vert(&self) -> usize {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_num_vert(self.ptr) }
    }

    /// Number of triangles.
    #[must_use]
    pub fn num_tri(&self) -> usize {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_num_tri(self.ptr) }
    }

    /// Axis-aligned bounding box.
    ///
    /// Returns a [`BoundingBox`] with spatial query methods (containment,
    /// overlap, union, transforms). Returns `None` if the manifold is empty.
    #[must_use]
    pub fn bounding_box(&self) -> Option<BoundingBox> {
        if self.is_empty() {
            return None;
        }
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        let ptr = owned(unsafe { manifold_bounding_box(self.ptr) });
        Some(BoundingBox { ptr })
    }

    // ── Boolean operations ──────────────────────────────────────────

    /// Boolean difference: `self - other`.
    #[must_use]
    pub fn difference(&self, other: &Self) -> Self {
        // SAFETY: self.ptr and other.ptr are valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_difference(self.ptr, other.ptr) })
    }

    /// Boolean union: `self + other`.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        // SAFETY: self.ptr and other.ptr are valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_union(self.ptr, other.ptr) })
    }

    /// Boolean intersection: `self ∩ other`.
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        // SAFETY: self.ptr and other.ptr are valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_intersection(self.ptr, other.ptr) })
    }

    /// Generic boolean operation with an explicit operation type.
    ///
    /// Prefer the specific methods ([`union`](Self::union),
    /// [`difference`](Self::difference), [`intersection`](Self::intersection))
    /// or operator overloads (`+`, `-`, `^`) for readability. This method
    /// is useful when the operation type is determined at runtime.
    #[must_use]
    pub fn boolean(&self, other: &Self, op: OpType) -> Self {
        // SAFETY: self.ptr and other.ptr are valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_boolean(self.ptr, other.ptr, op.to_ffi()) })
    }

    /// Decompose into topologically disconnected pieces.
    ///
    /// An enclosed void (a negative-volume shell) stays with the shell that
    /// encloses it, so a hollow sphere is one piece. 3.x returned the void
    /// as a separate, inside-out manifold. If everything is connected, the
    /// result is one copy of `self`.
    #[must_use]
    pub fn decompose(&self) -> Vec<Self> {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::take_vec(owned(unsafe { manifold_decompose(self.ptr) }))
    }

    /// Copy the elements out of a vector and delete it.
    fn take_vec(vec_ptr: *mut ManifoldManifoldVec) -> Vec<Self> {
        // SAFETY: vec_ptr is valid.
        let len = unsafe { manifold_manifold_vec_length(vec_ptr) };
        let mut result = Vec::with_capacity(len);
        for i in 0..len {
            // SAFETY: vec_ptr is valid and i is in bounds. The call returns a
            // new handle holding a copy of element i.
            result.push(Self::from_handle(unsafe {
                manifold_manifold_vec_get(vec_ptr, i)
            }));
        }

        // SAFETY: vec_ptr is valid and no longer needed.
        unsafe { manifold_delete_manifold_vec(vec_ptr) };
        result
    }

    // ── Convex hull ─────────────────────────────────────────────────

    /// Convex hull of this manifold.
    #[must_use]
    pub fn hull(&self) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_hull(self.ptr) })
    }

    /// Convex hull of multiple manifolds combined.
    #[must_use]
    pub fn batch_hull(manifolds: &[Self]) -> Self {
        if manifolds.is_empty() {
            return Self::empty();
        }
        // SAFETY: takes no arguments and returns a new handle.
        let vec_ptr = owned(unsafe { manifold_manifold_empty_vec() });
        for m in manifolds {
            // SAFETY: vec_ptr and m.ptr are valid. push_back copies the
            // manifold into the vector, so m keeps its own handle.
            unsafe { manifold_manifold_vec_push_back(vec_ptr, m.ptr) };
        }
        // SAFETY: vec_ptr is valid until it is deleted below, and the call
        // returns a new handle.
        let ptr = owned(unsafe { manifold_batch_hull(vec_ptr) });
        // SAFETY: vec_ptr is valid and no longer needed.
        unsafe { manifold_delete_manifold_vec(vec_ptr) };
        Self { ptr }
    }

    fn to_vec3s(points: &[[f64; 3]]) -> Vec<ManifoldVec3> {
        points
            .iter()
            .map(|&[x, y, z]| ManifoldVec3 { x, y, z })
            .collect()
    }

    /// Split into convex pieces that together fill the same space, to within
    /// epsilon.
    ///
    /// `tolerance` is how far the pieces may extend beyond the surface of
    /// `self`, which gives far fewer of them for curved concave shapes. They
    /// then overlap each other as well. Pass 0 for an exact decomposition. An
    /// empty manifold gives an empty vector. The pieces have no properties.
    ///
    /// The surface should not cross itself by more than epsilon. The pieces are
    /// still convex if it does, but there they can overlap, fill too much or
    /// leave parts out.
    #[must_use]
    pub fn convex_decomposition(&self, tolerance: f64) -> Vec<Self> {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::take_vec(owned(unsafe {
            manifold_convex_decomposition(self.ptr, tolerance)
        }))
    }

    /// Convex hull of a set of 3D points. A non-finite point gives an empty
    /// manifold with `NonFiniteVertex` (check [`status`](Self::status)).
    #[must_use]
    pub fn hull_pts(points: &[[f64; 3]]) -> Self {
        let vec3s = Self::to_vec3s(points);
        // SAFETY: takes plain values and returns a new handle.
        Self::from_handle(unsafe { manifold_hull_pts(vec3s.as_ptr(), vec3s.len()) })
    }

    // ── Mirror ──────────────────────────────────────────────────────

    /// Mirror across a plane through the origin with the given normal.
    ///
    /// A zero or non-finite normal gives an invalid manifold (check
    /// [`status`](Self::status)).
    #[must_use]
    pub fn mirror(&self, normal: [f64; 3]) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_mirror(self.ptr, normal[0], normal[1], normal[2]) })
    }

    // ── Refinement ──────────────────────────────────────────────────

    /// Increase the density of the mesh by splitting each edge into `n` pieces.
    #[must_use]
    pub fn refine(&self, n: i32) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_refine(self.ptr, n) })
    }

    /// Refine so that edges are roughly `length` long. The sign of `length`
    /// is ignored.
    #[must_use]
    pub fn refine_to_length(&self, length: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_refine_to_length(self.ptr, length) })
    }

    /// Refine toward the smooth surface that the halfedge tangents define
    /// (such as those [`smooth_by_normals`](Self::smooth_by_normals)
    /// creates), to roughly `tolerance` from it. The sign of `tolerance` is
    /// ignored, and zero or NaN gives an invalid manifold. Without tangents
    /// the result is a copy.
    #[must_use]
    pub fn refine_to_tolerance(&self, tolerance: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_refine_to_tolerance(self.ptr, tolerance) })
    }

    /// Simplify the mesh, removing vertices while every surface moves by less
    /// than `tolerance`. The result contains a subset of the original
    /// vertices; exactly which ones depends on upstream's decimation.
    #[must_use]
    pub fn simplify(&self, tolerance: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_simplify(self.ptr, tolerance) })
    }

    /// Remove degenerate triangles and collapse coplanar edges that are not
    /// important boundaries, such as a vertex in the middle of a flat face.
    ///
    /// The mesh constructors ([`from_meshgl`](Self::from_meshgl) and friends)
    /// keep both, so call this after building from a mesh that may have them.
    /// [`simplify`](Self::simplify) also removes them, but decimates within
    /// its tolerance too and is slower.
    #[must_use]
    pub fn remove_degenerates(&self) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_remove_degenerates(self.ptr) })
    }

    // ── Smoothing ───────────────────────────────────────────────────

    /// Smooth the manifold by converting sharp edges to smooth curves, using
    /// the vertex normals in MeshGL property channels 3-5 (see
    /// [`calculate_normals`](Self::calculate_normals)).
    ///
    /// Zero-length normals count as missing and defer to their neighbors, and
    /// fewer than three properties count as missing normals. Where normals
    /// disagree at a vertex, the edge stays sharp.
    ///
    /// The normals are read in the current frame of this manifold. They only
    /// follow earlier transforms if they were recorded, see
    /// [`flag_normals`](Self::flag_normals).
    #[must_use]
    pub fn smooth_by_normals(&self) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_smooth_by_normals(self.ptr) })
    }

    // ── Additional constructors ─────────────────────────────────────

    /// Regular tetrahedron centered at the origin, with one vertex at
    /// (1, 1, 1) and edge length `2 * sqrt(2)`.
    #[must_use]
    pub fn tetrahedron() -> Self {
        // SAFETY: takes no arguments and returns a new handle.
        Self::from_handle(unsafe { manifold_tetrahedron() })
    }

    /// Revolve a 2D cross-section around the Y axis to create a solid of revolution.
    ///
    /// Only the part of the cross-section on the positive-X side is used.
    /// `revolve_degrees` must be finite and nonzero: a negative value
    /// revolves the other way, and values beyond 360 are clamped to a full
    /// revolution. A zero or non-finite angle gives an invalid manifold
    /// (check [`status`](Self::status)). An empty cross-section, or one with
    /// nothing at positive X, gives an empty manifold with no error.
    ///
    /// `quality` is a [`CircularQuality`] or a plain segment count (`0` for
    /// the default quality). The count is for a full circle, and a partial
    /// revolve uses the matching fraction of it, rounded up. Use
    /// [`CircularQuality::for_divisions`] to ask for a number of divisions
    /// across the arc.
    #[must_use]
    pub fn revolve(
        cross_section: &CrossSection,
        quality: impl Into<CircularQuality>,
        revolve_degrees: f64,
    ) -> Self {
        let q = quality.into().to_sys();
        // SAFETY: cross_section.ptr is valid for the call, and the call returns a new handle.
        let poly_ptr = owned(unsafe { manifold_cross_section_to_polygons(cross_section.ptr) });
        // SAFETY: poly_ptr and &q are valid for the call, and the call returns a new handle.
        let ptr = owned(unsafe { manifold_revolve(poly_ptr, &q, revolve_degrees) });
        // SAFETY: poly_ptr is valid and no longer needed.
        unsafe { manifold_delete_polygons(poly_ptr) };
        Self { ptr }
    }

    /// A solid that passes through a series of cross-sections in space, like a
    /// wing through its sections.
    ///
    /// Each profile comes with its pose, an affine transformation like that of
    /// [`transform`](Self::transform).
    ///
    /// Each step from one profile to the next has straight sides, so a curve
    /// needs enough profiles. The result is the union of all steps: a path can
    /// cross itself, and is closed if it ends where it starts.
    ///
    /// The profiles can be of any shape. If two of them hardly differ in more
    /// than size and place, the same points are pairs. If not, the outlines are
    /// paired by the place, the direction and the length of their parts, keep
    /// mirror lines and half turns that both have, and twisted sides are
    /// divided, to be closer than 1% of the size of the profiles. This only
    /// looks at the 2D coordinates, so to twist the solid, turn the poses, and
    /// by less than 90 degrees for each step. Of two profiles that face
    /// opposite ways, one is seen from the back.
    ///
    /// If one profile has more holes or parts than the other one, a hole opens
    /// to the side or ends at a point on the way, and a part divides in the
    /// middle between those that it becomes. If the sides would cross in any
    /// case, the step connects the profiles where they overlap, seen along its
    /// direction. This is not possible if the plane of one profile cuts through
    /// the other. That gives an invalid manifold (check
    /// [`status`](Self::status)), and so do fewer than two profiles.
    ///
    /// A pose with a scale of zero makes a tip. A step within a plane adds
    /// nothing, so it can be used for a sudden change.
    #[must_use]
    pub fn loft(profiles: &[(&CrossSection, [f64; 12])]) -> Self {
        let mut polygons = Vec::with_capacity(profiles.len());
        let mut poses = Vec::with_capacity(12 * profiles.len());
        for (cross_section, pose) in profiles {
            // SAFETY: cross_section.ptr is valid for the call, and the call returns a new handle.
            let ptr = owned(unsafe { manifold_cross_section_to_polygons(cross_section.ptr) });
            polygons.push(ptr.cast_const());
            poses.extend_from_slice(pose);
        }
        // SAFETY: both arrays are valid for the call, with one handle and 12
        // numbers for each profile, and the call returns a new handle.
        let ptr = owned(unsafe {
            manifold_loft(
                polygons.as_ptr(),
                poses.as_ptr(),
                polygons.len(),
                std::ptr::null(),
            )
        });
        for poly_ptr in polygons {
            // SAFETY: poly_ptr is valid and no longer needed.
            unsafe { manifold_delete_polygons(poly_ptr.cast_mut()) };
        }
        Self { ptr }
    }

    /// Extrude with full control over slicing, twist, and scale.
    ///
    /// `scale_x` and `scale_y` scale the top relative to the bottom. A height
    /// that is not positive and finite, negative `slices`, a non-finite twist,
    /// or a negative or non-finite scale gives an invalid manifold (check
    /// [`status`](Self::status)). An empty cross-section gives an empty
    /// manifold with no error.
    #[must_use]
    pub fn extrude_with_options(
        cross_section: &CrossSection,
        height: f64,
        slices: i32,
        twist_degrees: f64,
        scale_x: f64,
        scale_y: f64,
    ) -> Self {
        // SAFETY: cross_section.ptr is valid for the call, and the call returns a new handle.
        let poly_ptr = owned(unsafe { manifold_cross_section_to_polygons(cross_section.ptr) });
        // SAFETY: the input handles are valid (invariant), and the call returns a new handle.
        let ptr = owned(unsafe {
            manifold_extrude(poly_ptr, height, slices, twist_degrees, scale_x, scale_y)
        });
        // SAFETY: poly_ptr is valid and no longer needed.
        unsafe { manifold_delete_polygons(poly_ptr) };
        Self { ptr }
    }

    /// Split by another manifold (instead of a plane).
    #[must_use]
    pub fn split(&self, cutter: &Self) -> (Self, Self) {
        // SAFETY: self.ptr and cutter.ptr are valid (invariant). The call
        // returns two new handles.
        let pair = unsafe { manifold_split(self.ptr, cutter.ptr) };
        (
            Self::from_handle(pair.first),
            Self::from_handle(pair.second),
        )
    }

    /// Minkowski sum of two manifolds.
    #[must_use]
    pub fn minkowski_sum(&self, other: &Self) -> Self {
        // SAFETY: self.ptr and other.ptr are valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_minkowski_sum(self.ptr, other.ptr) })
    }

    /// Minkowski difference of two manifolds.
    #[must_use]
    pub fn minkowski_difference(&self, other: &Self) -> Self {
        // SAFETY: self.ptr and other.ptr are valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_minkowski_difference(self.ptr, other.ptr) })
    }

    /// The space that this manifold passes through while it moves along a path.
    ///
    /// Each pose is an affine transformation like that of
    /// [`transform`](Self::transform). It can move, turn, scale and shear. A
    /// scale of zero is fine, but a pose that mirrors gives an invalid manifold.
    ///
    /// Between two poses each vertex moves in a straight line, so use enough of
    /// them for turns. A large face that turns can reach a bit too far, so split
    /// it with [`refine_to_length`](Self::refine_to_length) first if that
    /// matters. If it only moves, the result is exact. For a closed loop, repeat
    /// the first pose at the end.
    #[must_use]
    pub fn sweep(&self, path: &[[f64; 12]]) -> Self {
        // SAFETY: self.ptr is valid (invariant), path holds 12 numbers for each
        // pose, and the call returns a new handle.
        Self::from_handle(unsafe { manifold_sweep(self.ptr, path.as_ptr().cast(), path.len()) })
    }

    /// The space that this manifold passes through while it changes its shape.
    ///
    /// The closure receives `(x, y, z, time)` and returns `[x', y', z']`. It
    /// gives each vertex its own way, so that a solid can bend, twist or turn
    /// into another one while it moves. It is called for each vertex at the
    /// times 0, 1 / `num_steps`, ..., 1. In between each vertex moves in a
    /// straight line, so use enough steps, and split large faces with
    /// [`refine_to_length`](Self::refine_to_length) first.
    ///
    /// The result never overlaps itself, even if the function makes the solid do
    /// so for a while. Where that turns parts of it inside out, they also
    /// count as space that it passes through. Only if they are already inside
    /// out at time 0, some of the space there can be missing. A solid that is
    /// inside out as a whole at one of the times gives an invalid manifold, and
    /// so does a `num_steps` below one.
    #[must_use]
    pub fn sweep_warp<F>(&self, num_steps: i32, f: F) -> Self
    where
        F: FnMut(f64, f64, f64, f64) -> [f64; 3],
    {
        struct Context<F> {
            f: F,
            panic: Option<PanicPayload>,
        }

        unsafe extern "C" fn trampoline<F>(
            x: f64,
            y: f64,
            z: f64,
            time: f64,
            ctx: *mut std::ffi::c_void,
        ) -> ManifoldVec3
        where
            F: FnMut(f64, f64, f64, f64) -> [f64; 3],
        {
            // SAFETY: ctx was created from a &mut Context below and is valid
            // for the duration of the manifold_sweep_warp call, which runs one
            // callback at a time.
            let ctx = unsafe { &mut *(ctx as *mut Context<F>) };
            let mut point = [x, y, z];
            if ctx.panic.is_none() {
                let f = std::panic::AssertUnwindSafe(|| (ctx.f)(x, y, z, time));
                // Unwinding through C is UB, so the panic waits for its return.
                match std::panic::catch_unwind(f) {
                    Ok(result) => point = result,
                    Err(payload) => ctx.panic = Some(payload),
                }
            }
            let [x, y, z] = point;
            ManifoldVec3 { x, y, z }
        }

        let mut ctx = Context { f, panic: None };
        let ctx_ptr = &mut ctx as *mut Context<F> as *mut std::ffi::c_void;
        // SAFETY: self.ptr is valid (invariant). The trampoline and ctx are
        // valid for the duration of this call, and upstream runs the callback
        // before returning. The call returns a new handle.
        let ptr = owned(unsafe {
            manifold_sweep_warp(self.ptr, num_steps, Some(trampoline::<F>), ctx_ptr)
        });
        if let Some(payload) = ctx.panic.take() {
            // SAFETY: ptr came from the call above and is not returned.
            unsafe { manifold_delete_manifold(ptr) };
            std::panic::resume_unwind(payload);
        }
        Self { ptr }
    }

    pub(crate) fn sweep_cross_section(cross_section: &CrossSection, path: &[[f64; 12]]) -> Self {
        // SAFETY: cross_section.ptr is valid for the call, and the call returns a new handle.
        let poly_ptr = owned(unsafe { manifold_cross_section_to_polygons(cross_section.ptr) });
        // SAFETY: poly_ptr is valid, path holds 12 numbers for each pose, and
        // the call returns a new handle.
        let ptr =
            owned(unsafe { manifold_sweep_polygons(poly_ptr, path.as_ptr().cast(), path.len()) });
        // SAFETY: poly_ptr is valid and no longer needed.
        unsafe { manifold_delete_polygons(poly_ptr) };
        Self { ptr }
    }

    /// Resolves the places where this manifold overlaps itself, for example
    /// after a [`warp`](Self::warp) or because the input mesh already does.
    ///
    /// The surface is closed, even if it crosses itself, so it winds around each
    /// point a whole number of times. The result is the space where that number
    /// is positive: parts that overlap or contain each other become one solid.
    /// Parts that are inside out take away from the others, and vanish where
    /// there is nothing to take. Solids that only touch in an edge or a vertex
    /// stay apart, as separate components.
    ///
    /// If nothing overlaps or touches, the result is this manifold, unchanged.
    /// Faces that touch within the precision are joined, as in a boolean.
    ///
    /// Where many faces touch or cross in one place, rounding leaves some
    /// limits: the result can still cross itself by a tiny bit, or keep a sheet
    /// without a volume, and calling this again can change the mesh there.
    /// Parts of less than about 100 times the precision can get lost.
    #[must_use]
    pub fn remove_overlaps(&self) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_remove_overlaps(self.ptr) })
    }

    /// Project the manifold onto the XY plane, returning 2D polygons.
    #[must_use]
    pub fn project(&self) -> Vec<Vec<[f64; 2]>> {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        let poly_ptr = owned(unsafe { manifold_project(self.ptr) });
        let result = read_polygons(poly_ptr);
        // SAFETY: poly_ptr is valid and no longer needed.
        unsafe { manifold_delete_polygons(poly_ptr) };
        result
    }

    // ── Additional queries ──────────────────────────────────────────

    /// Number of edges.
    #[must_use]
    pub fn num_edge(&self) -> usize {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_num_edge(self.ptr) }
    }

    /// Number of properties per vertex, not counting position. A mesh from
    /// [`to_meshgl64`](Self::to_meshgl64) has this many plus 3.
    #[must_use]
    pub fn num_prop(&self) -> usize {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_num_prop(self.ptr) }
    }

    /// The manifold's epsilon: its [`precision`](Self::precision) times its
    /// bounding box scale, or `-1.0` if it is empty. Geometry closer than
    /// this counts as coplanar or degenerate.
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_epsilon(self.ptr) }
    }

    /// The manifold's relative precision, which scaled by its bounding box
    /// gives its [`epsilon`](Self::epsilon).
    ///
    /// Each manifold carries its own. A manifold built from a [`MeshGL64`]
    /// (including the default [`from_mesh_f64`](Self::from_mesh_f64) path)
    /// or read from OBJ gets [`MIN_RELATIVE_PRECISION`](Self::MIN_RELATIVE_PRECISION),
    /// `1e-12`. One built from a [`MeshGL`] and every built shape (`cube`,
    /// `sphere`, `extrude`, ...) gets `f32::EPSILON`, about `1.2e-7`.
    /// Booleans, Minkowski and multi-input hulls use the smallest precision
    /// among their non-empty inputs (an empty boolean or Minkowski result uses
    /// the smallest of all of them). Other operations keep their input's.
    /// Use [`with_precision`](Self::with_precision) to change it.
    ///
    /// This evaluates the manifold, under an attached
    /// [`ExecutionContext`](crate::ExecutionContext) if there is one.
    #[must_use]
    pub fn precision(&self) -> f64 {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_get_precision(self.ptr) }
    }

    /// Evaluate this manifold and return it carrying relative precision
    /// `rel_precision` for later operations. The mesh is not recomputed.
    ///
    /// `0.0`, negative and non-finite values give `f32::EPSILON`, even for a
    /// manifold built from a [`MeshGL64`]. Positive values below
    /// [`MIN_RELATIVE_PRECISION`](Self::MIN_RELATIVE_PRECISION) are raised
    /// to it. Since a boolean uses the smallest precision of its inputs,
    /// `a.with_precision(Manifold::MIN_RELATIVE_PRECISION)` keeps a whole
    /// boolean of `a` and built shapes at double precision.
    #[must_use]
    pub fn with_precision(&self, rel_precision: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_with_precision(self.ptr, rel_precision) })
    }

    /// Number of property vertices (may differ from `num_vert` when vertices
    /// are split to accommodate different property values).
    #[must_use]
    pub fn num_prop_vert(&self) -> usize {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_num_prop_vert(self.ptr) }
    }

    /// Genus of the manifold (topological measure: 0 for sphere, 1 for torus, etc).
    #[must_use]
    pub fn genus(&self) -> i32 {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_genus(self.ptr) }
    }

    /// Original ID of this manifold (for tracking through operations).
    #[must_use]
    pub fn original_id(&self) -> i32 {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_original_id(self.ptr) }
    }

    /// Mark this manifold as an original, removing its relations to ancestor
    /// meshes so boolean operations can track it.
    ///
    /// `id` is the ID to assign. Pass a negative value (upstream's default is
    /// `-1`) for a new unique ID, or `0` to match all default-constructed
    /// manifolds, which skips tracking the joints between inputs. Use
    /// [`original_id`](Self::original_id) to read the ID back, and
    /// [`reserve_ids`] to pre-allocate ID ranges.
    #[must_use]
    pub fn as_original(&self, id: i32) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_as_original(self.ptr, id) })
    }

    /// Winding number of `point` with respect to this manifold: 0 outside,
    /// and non-zero (typically 1) inside a simple closed surface. Overlapping
    /// regions can give a magnitude above 1.
    #[must_use]
    pub fn winding_number(&self, point: [f64; 3]) -> i32 {
        // SAFETY: self.ptr is valid (invariant).
        unsafe { manifold_winding_number(self.ptr, point[0], point[1], point[2]) }
    }

    /// Minimum gap between this manifold and another, searching up to `search_length`.
    #[must_use]
    pub fn min_gap(&self, other: &Self, search_length: f64) -> f64 {
        // SAFETY: self.ptr and other.ptr are valid (invariant).
        unsafe { manifold_min_gap(self.ptr, other.ptr, search_length) }
    }

    // ── Cancellable evaluation ──────────────────────────────────────

    /// Force evaluation of this manifold's lazy CSG tree.
    ///
    /// Manifold operations are lazy: building a CSG tree is cheap and
    /// synchronous; the actual evaluation happens when something queries
    /// the result. Most queries (`num_tri`, mesh extraction, volume,
    /// etc.) also force evaluation as a side effect, but not all of them
    /// observe an attached [`ExecutionContext`](crate::ExecutionContext).
    /// This method is the primary way to force evaluation under a context
    /// without consuming a property.
    ///
    /// To run the evaluation under a cancellable
    /// [`ExecutionContext`](crate::ExecutionContext), use
    /// [`Manifold::with_context`] first:
    ///
    /// ```no_run
    /// # use manifold3d::{ExecutionContext, Manifold};
    /// # let manifold = Manifold::cube(1.0, 1.0, 1.0, true);
    /// let ctx = ExecutionContext::new();
    /// manifold.with_context(&ctx).status()?;
    /// # Ok::<(), manifold3d::CsgError>(())
    /// ```
    pub fn status(&self) -> Result<(), CsgError> {
        CsgError::from_status(self.raw_status())
    }

    /// Force evaluation of this manifold's lazy CSG tree and return the raw
    /// manifold3d status code.
    ///
    /// Prefer [`status`](Self::status) when you only need success/failure.
    #[must_use]
    pub fn raw_status(&self) -> manifold3d_sys::ManifoldError {
        // SAFETY: self.ptr is a valid handle.
        unsafe { manifold_status(self.ptr) }
    }

    /// Return a copy of this manifold with `ctx` attached. The next eager op
    /// that consumes an execution context (such as [`status`](Self::status)
    /// or `refine*`) on the returned value observes `ctx`. Deferred ops
    /// (booleans, transforms, batch ops) ignore the attached context
    /// and produce results with no attached context.
    ///
    /// See the [`execution`](crate::execution) module docs for the
    /// full pattern. Equivalent to upstream's `manifold_with_context`.
    ///
    /// The returned `Manifold` internally holds a `shared_ptr` to the
    /// context's state (managed on the C++ side via `std::atomic_store`),
    /// so it remains valid even if `ctx` is dropped before the eager op
    /// runs:
    ///
    /// ```no_run
    /// # use manifold3d::{ExecutionContext, Manifold};
    /// // Build a deferred CSG tree whose eager evaluation will need to
    /// // consult the attached context, then attach + drop ctx + eval.
    /// let tree = &Manifold::cube(1.0, 1.0, 1.0, true)
    ///     - &Manifold::sphere(0.6, 32);
    /// let attached = {
    ///     let ctx = ExecutionContext::new();
    ///     tree.with_context(&ctx)
    ///     // ctx drops here; `attached` still holds the inner state
    ///     // via shared_ptr, so the eager op below is safe.
    /// };
    /// attached.status()?;
    /// # Ok::<(), manifold3d::CsgError>(())
    /// ```
    #[must_use]
    pub fn with_context(&self, ctx: &crate::ExecutionContext) -> Self {
        // SAFETY: self.ptr and ctx.as_ptr() are valid, and the call returns a
        // new handle. Upstream copies ctx's internal shared_ptr into the
        // returned Manifold, so ctx is safe to drop before the returned
        // Manifold's eager op runs.
        Self::from_handle(unsafe { manifold_with_context(self.ptr, ctx.as_ptr()) })
    }

    // ── Spatial queries ──────────────────────────────────────────────

    /// Cast a ray against this manifold, returning all intersection hits.
    ///
    /// The ray goes from `origin` to `end`. Returns a list of [`RayHit`](crate::RayHit)
    /// results, each containing the original and face IDs, the parametric
    /// distance, the hit position and the surface normal.
    #[must_use]
    pub fn ray_cast(&self, origin: [f64; 3], end: [f64; 3]) -> Vec<crate::RayHit> {
        // SAFETY: self.ptr is valid and the call returns a new hit vector.
        let hits = unsafe {
            manifold_ray_cast(
                self.ptr, origin[0], origin[1], origin[2], end[0], end[1], end[2],
            )
        };
        Self::collect_hits(hits)
    }

    /// Closest surface point for each query point, in input order.
    /// Distance is in model units, or infinite for an empty manifold or a
    /// non-finite query point.
    #[must_use]
    pub fn nearest_point(&self, points: &[[f64; 3]]) -> Vec<crate::RayHit> {
        let points = Self::to_vec3s(points);
        // SAFETY: self.ptr and the points are valid for the call, which returns
        // a new hit vector.
        let hits = unsafe { manifold_nearest_point(self.ptr, points.as_ptr(), points.len()) };
        Self::collect_hits(hits)
    }

    fn collect_hits(ptr: *mut ManifoldRayHitVec) -> Vec<crate::RayHit> {
        // Free the vector even if collecting the hits panics.
        struct HitVec(*mut ManifoldRayHitVec);

        impl Drop for HitVec {
            fn drop(&mut self) {
                // SAFETY: HitVec owns the vector returned by the query.
                unsafe { manifold_delete_ray_hit_vec(self.0) };
            }
        }

        let hits = HitVec(owned(ptr));
        // SAFETY: hits.0 is valid.
        let len = unsafe { manifold_ray_hit_vec_length(hits.0) };
        (0..len)
            .map(|i| {
                // SAFETY: hits.0 is valid and i is in range (i < len).
                let hit = unsafe { manifold_ray_hit_vec_get(hits.0, i) };
                crate::RayHit {
                    original_id: hit.original_id,
                    face_id: hit.face_id,
                    distance: hit.distance,
                    position: [hit.position.x, hit.position.y, hit.position.z],
                    normal: [hit.normal.x, hit.normal.y, hit.normal.z],
                    crossing: hit.crossing,
                }
            })
            .collect()
    }

    /// Calculate vertex normals and store them in MeshGL property channels
    /// 3-5: the first three properties after position, so
    /// [`num_prop`](Self::num_prop), which does not count position, is at
    /// least 3.
    ///
    /// Edges sharper than `min_sharp_angle` (degrees) stay sharp, with
    /// different normals on each side. Upstream's default is `52.5`. The
    /// normals follow later transforms and booleans, and
    /// [`to_meshgl64`](Self::to_meshgl64) / [`to_meshgl`](Self::to_meshgl)
    /// return them in world space, flagged per run (see
    /// [`MeshGL64::has_normals`](crate::MeshGL64::has_normals)). To record
    /// normals written with [`set_properties`](Self::set_properties), use
    /// [`flag_normals`](Self::flag_normals).
    #[must_use]
    pub fn calculate_normals(&self, min_sharp_angle: f64) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_calculate_normals(self.ptr, min_sharp_angle) })
    }

    /// Set whether the first three properties are recorded as vertex normals.
    /// No property values change. Recorded normals follow transforms and
    /// booleans, while other properties do not.
    ///
    /// [`calculate_normals`](Self::calculate_normals) already records the
    /// normals it writes. Use this for normals that you write with
    /// [`set_properties`](Self::set_properties), before any transform they
    /// should follow. They should be outward unit vectors in the current frame
    /// of this manifold, or zero if missing.
    ///
    /// This does nothing if there are fewer than three properties.
    #[must_use]
    pub fn flag_normals(&self, has_normals: bool) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_flag_normals(self.ptr, i32::from(has_normals)) })
    }

    /// Calculate Gaussian and mean curvature and store as vertex properties.
    #[must_use]
    pub fn calculate_curvature(&self, gaussian_idx: i32, mean_idx: i32) -> Self {
        // SAFETY: self.ptr is valid (invariant), and the call returns a new handle.
        Self::from_handle(unsafe { manifold_calculate_curvature(self.ptr, gaussian_idx, mean_idx) })
    }

    // ── Warp ────────────────────────────────────────────────────────

    /// Apply a warp function to deform each vertex.
    ///
    /// The closure receives `(x, y, z)` and returns `[x', y', z']`.
    ///
    /// The result has no smoothing tangents and no recorded-normal run
    /// flags, so later refinement does not use directions from the old
    /// surface. Property values, including earlier normals, are kept. Call
    /// [`calculate_normals`](Self::calculate_normals) and
    /// [`smooth_by_normals`](Self::smooth_by_normals) after warping to
    /// smooth again, or use [`transform`](Self::transform) for an affine
    /// change that should keep them.
    #[must_use]
    pub fn warp<F>(&self, f: F) -> Self
    where
        F: FnMut(f64, f64, f64) -> [f64; 3],
    {
        struct Context<'a, F> {
            f: &'a mut F,
            panic: Mutex<Option<PanicPayload>>,
        }

        unsafe extern "C" fn trampoline<F>(
            x: f64,
            y: f64,
            z: f64,
            ctx: *mut std::ffi::c_void,
        ) -> ManifoldVec3
        where
            F: FnMut(f64, f64, f64) -> [f64; 3],
        {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: ctx was created from a &mut Context below and is valid
                // for the duration of the manifold_warp call.
                let ctx = unsafe { &mut *(ctx as *mut Context<'_, F>) };
                (ctx.f)(x, y, z)
            }));
            match result {
                Ok([rx, ry, rz]) => ManifoldVec3 {
                    x: rx,
                    y: ry,
                    z: rz,
                },
                Err(payload) => {
                    // Return the original point to avoid UB from unwinding
                    // through C, then resume the panic after the FFI call.
                    // SAFETY: ctx was created from a &mut Context below and is
                    // valid for the duration of the manifold_warp call.
                    let ctx = unsafe { &*(ctx as *const Context<'_, F>) };
                    store_panic(&ctx.panic, payload);
                    ManifoldVec3 { x, y, z }
                }
            }
        }

        let mut closure = f;
        let mut ctx = Context {
            f: &mut closure,
            panic: Mutex::new(None),
        };
        let ctx_ptr = &mut ctx as *mut Context<'_, F> as *mut std::ffi::c_void;
        // SAFETY: self.ptr is valid (invariant). The trampoline and ctx are
        // valid for the duration of this call, and upstream's Warp runs the
        // callback before returning. The call returns a new handle.
        let ptr = owned(unsafe { manifold_warp(self.ptr, Some(trampoline::<F>), ctx_ptr) });
        if let Some(payload) = take_stored_panic(&ctx.panic) {
            // SAFETY: ptr came from the call above and is not returned.
            unsafe { manifold_delete_manifold(ptr) };
            std::panic::resume_unwind(payload);
        }
        Self { ptr }
    }

    /// Apply a warp function to every vertex at once.
    ///
    /// Like [`warp`](Self::warp), but the closure runs once, with all vertex
    /// positions, which it may overwrite in place. Those become the vertices
    /// of the result. `self` is not changed, since the slice belongs to a
    /// copy. For an errored manifold the closure is not called and the
    /// result keeps the error. A non-finite position gives an empty result
    /// with [`NonFiniteVertex`](manifold3d_sys::ManifoldError::NonFiniteVertex).
    ///
    /// Like [`warp`](Self::warp), it drops smoothing tangents and
    /// recorded-normal run flags but keeps property values.
    ///
    /// This crosses the FFI boundary once instead of once per vertex, and
    /// lets the closure see every vertex together.
    #[must_use]
    pub fn warp_batch<F>(&self, f: F) -> Self
    where
        F: FnOnce(&mut [[f64; 3]]),
    {
        let mut ctx = BatchContext {
            f: Some(f),
            panic: None,
        };
        let ctx_ptr = &mut ctx as *mut BatchContext<F> as *mut std::ffi::c_void;
        // SAFETY: self.ptr is valid (invariant). The trampoline and ctx are
        // valid for the duration of this call, and upstream runs the callback
        // at most once, before returning. The call returns a new handle.
        let ptr = owned(unsafe {
            manifold_warp_batch(self.ptr, Some(batch_trampoline::<F, 3>), ctx_ptr)
        });
        if let Some(payload) = ctx.panic.take() {
            // SAFETY: ptr came from the call above and is not returned.
            unsafe { manifold_delete_manifold(ptr) };
            std::panic::resume_unwind(payload);
        }
        Self { ptr }
    }

    // ── Set properties ──────────────────────────────────────────────

    /// Set custom vertex properties using a callback.
    ///
    /// The closure receives `(new_props, position, old_props)` where:
    /// - `new_props`: mutable slice of `num_prop` f64s to write
    /// - `position`: the vertex position `[x, y, z]`
    /// - `old_props`: the existing properties (length = current `self.num_prop()`)
    #[must_use]
    pub fn set_properties<F>(&self, num_prop: usize, mut f: F) -> Self
    where
        F: FnMut(&mut [f64], [f64; 3], &[f64]),
    {
        assert!(
            num_prop <= i32::MAX as usize,
            "num_prop must fit in i32 for the C API"
        );
        let old_num_prop = self.num_prop();
        let new_num_prop = num_prop;

        struct Context<'a, F> {
            f: &'a mut F,
            old_num_prop: usize,
            new_num_prop: usize,
            panic: Mutex<Option<PanicPayload>>,
        }

        unsafe extern "C" fn trampoline<F>(
            new_prop: *mut f64,
            position: ManifoldVec3,
            old_prop: *const f64,
            ctx: *mut std::ffi::c_void,
        ) where
            F: FnMut(&mut [f64], [f64; 3], &[f64]),
        {
            // Catch panics to prevent UB from unwinding through C stack frames.
            // SAFETY: ctx was created from a &mut Context below and is valid
            // for the duration of the manifold_set_properties call.
            let ctx = unsafe { &mut *(ctx as *mut Context<'_, F>) };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let pos = [position.x, position.y, position.z];
                // SAFETY: new_prop has ctx.new_num_prop elements (guaranteed by C API).
                let new_slice =
                    unsafe { std::slice::from_raw_parts_mut(new_prop, ctx.new_num_prop) };
                // Zero the output buffer so panics in the closure don't leave
                // uninitialized memory in the manifold's property data.
                new_slice.fill(0.0);
                // SAFETY: old_prop may be null if the manifold has no custom properties.
                // When non-null, it has ctx.old_num_prop elements (guaranteed by C API).
                let old_slice = if old_prop.is_null() {
                    &[]
                } else {
                    // SAFETY: old_prop is non-null and has ctx.old_num_prop elements.
                    unsafe { std::slice::from_raw_parts(old_prop, ctx.old_num_prop) }
                };
                (ctx.f)(new_slice, pos, old_slice);
            }));
            if let Err(payload) = result {
                store_panic(&ctx.panic, payload);
            }
        }

        let mut ctx = Context {
            f: &mut f,
            old_num_prop,
            new_num_prop,
            panic: Mutex::new(None),
        };
        let ctx_ptr = &mut ctx as *mut Context<'_, F> as *mut std::ffi::c_void;
        // SAFETY: self.ptr is valid (invariant), num_prop fits in c_int
        // (checked by the assert above), and the trampoline and ctx are valid
        // for the duration of this call, which runs the callback before
        // returning. The call returns a new handle.
        let ptr = owned(unsafe {
            manifold_set_properties(
                self.ptr,
                num_prop as std::ffi::c_int,
                Some(trampoline::<F>),
                ctx_ptr,
            )
        });
        if let Some(payload) = take_stored_panic(&ctx.panic) {
            // SAFETY: ptr came from the call above and is not returned.
            unsafe { manifold_delete_manifold(ptr) };
            std::panic::resume_unwind(payload);
        }
        Self { ptr }
    }

    // ── OBJ I/O ─────────────────────────────────────────────────────
    //
    // OBJ I/O is unavailable on `wasm32-unknown-unknown` — manifold's
    // OBJ paths use `<iostream>` / `<sstream>`, which depend on libc++
    // localization machinery the freestanding wasm build excludes.
    // Use the binary `MeshGL64` API to round-trip mesh data on that
    // target.

    /// Parse a Manifold from Wavefront OBJ string content.
    ///
    /// The input should be the content of an .obj file (not a filename).
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub fn from_obj(obj_content: &str) -> Result<Self, CsgError> {
        let c_str = std::ffi::CString::new(obj_content)
            .map_err(|_| CsgError::InvalidInput("OBJ content contains null byte".into()))?;
        // SAFETY: the input handles are valid (invariant), and the call returns a new handle.
        let ptr = owned(unsafe { manifold_read_obj(c_str.as_ptr()) });
        // SAFETY: ptr is valid. Read-only status query.
        let status = unsafe { manifold_status(ptr) };
        if let Err(err) = CsgError::from_status(status) {
            // SAFETY: ptr is valid. Frees on error path.
            unsafe { manifold_delete_manifold(ptr) };
            return Err(err);
        }
        Ok(Self { ptr })
    }

    /// Export this Manifold as a Wavefront OBJ string.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    #[must_use]
    pub fn to_obj(&self) -> String {
        let mut result = String::new();

        unsafe extern "C" fn callback(data: *mut std::ffi::c_char, ctx: *mut std::ffi::c_void) {
            // Catch panics to prevent UB from unwinding through C stack frames.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: ctx was created from a &mut String and is valid for the call.
                let result = unsafe { &mut *(ctx as *mut String) };
                // SAFETY: data is a null-terminated C string provided by manifold3d.
                let c_str = unsafe { std::ffi::CStr::from_ptr(data) };
                *result = c_str.to_string_lossy().into_owned();
            }));
        }

        let ctx = &mut result as *mut String as *mut std::ffi::c_void;
        // SAFETY: self.ptr is valid (invariant), callback and ctx are valid for the call.
        unsafe { manifold_write_obj(self.ptr, Some(callback), ctx) };
        result
    }

    // ── Level set (SDF) ─────────────────────────────────────────────

    /// Construct a manifold from a signed distance function (SDF).
    ///
    /// The SDF closure receives `(x, y, z)` and returns the signed distance:
    /// positive inside the solid, negative outside. The manifold surface is
    /// at `level` (typically 0.0).
    ///
    /// * `bounds` - bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])`
    /// * `edge_length` - approximate edge length of the output mesh
    /// * `level` - the isosurface level (typically 0.0)
    /// * `tolerance` - tolerance for surface accuracy
    #[must_use]
    pub fn from_sdf<F>(
        f: F,
        bounds: ([f64; 3], [f64; 3]),
        edge_length: f64,
        level: f64,
        tolerance: f64,
    ) -> Self
    where
        F: Fn(f64, f64, f64) -> f64 + Sync,
    {
        Self::from_sdf_impl(
            f,
            bounds,
            edge_length,
            level,
            tolerance,
            std::ptr::null_mut(),
        )
    }

    /// Construct a manifold from an SDF, reporting progress and observing
    /// cancellation through an [`ExecutionContext`](crate::ExecutionContext).
    ///
    /// Like [`from_sdf`](Self::from_sdf), but the level-set evaluation runs on
    /// `ctx` directly (these static factories have no source manifold to attach
    /// a context to via [`with_context`](Self::with_context)). Cancelling `ctx`
    /// from another thread requests early termination; [`progress`](crate::ExecutionContext::progress)
    /// observes the in-flight fraction. Added upstream in v3.5.1.
    #[must_use]
    pub fn from_sdf_with_context<F>(
        ctx: &crate::ExecutionContext,
        f: F,
        bounds: ([f64; 3], [f64; 3]),
        edge_length: f64,
        level: f64,
        tolerance: f64,
    ) -> Self
    where
        F: Fn(f64, f64, f64) -> f64 + Sync,
    {
        Self::from_sdf_impl(f, bounds, edge_length, level, tolerance, ctx.as_ptr())
    }

    /// Shared body for [`from_sdf`](Self::from_sdf) /
    /// [`from_sdf_with_context`](Self::from_sdf_with_context). A null `ec`
    /// selects the non-context `manifold_level_set`; a non-null `ec` selects
    /// the ctx-aware factory.
    fn from_sdf_impl<F>(
        f: F,
        bounds: ([f64; 3], [f64; 3]),
        edge_length: f64,
        level: f64,
        tolerance: f64,
        ec: *mut ManifoldExecutionContext,
    ) -> Self
    where
        F: Fn(f64, f64, f64) -> f64 + Sync,
    {
        struct Context<'a, F> {
            f: &'a F,
            panic: Mutex<Option<PanicPayload>>,
        }

        unsafe extern "C" fn trampoline<F>(
            x: f64,
            y: f64,
            z: f64,
            ctx: *mut std::ffi::c_void,
        ) -> f64
        where
            F: Fn(f64, f64, f64) -> f64 + Sync,
        {
            // Catch panics to prevent UB from unwinding through C stack frames.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: ctx points to a Context with an F that is Sync, so
                // shared access from multiple C threads is sound.
                let ctx = unsafe { &*(ctx as *const Context<'_, F>) };
                (ctx.f)(x, y, z)
            }));
            match result {
                Ok(distance) => distance,
                Err(payload) => {
                    // Return large positive distance to avoid UB from
                    // unwinding through C, then resume after the FFI call.
                    // SAFETY: ctx points to a Context that remains valid for
                    // the duration of the manifold_level_set call.
                    let ctx = unsafe { &*(ctx as *const Context<'_, F>) };
                    store_panic(&ctx.panic, payload);
                    f64::MAX
                }
            }
        }

        let ctx = Context {
            f: &f,
            panic: Mutex::new(None),
        };
        let ctx_ptr = &ctx as *const Context<'_, F> as *mut std::ffi::c_void;
        // SAFETY: manifold_box takes plain values and returns a new handle.
        let box_ptr = owned(unsafe {
            manifold_box(
                bounds.0[0],
                bounds.0[1],
                bounds.0[2],
                bounds.1[0],
                bounds.1[1],
                bounds.1[2],
            )
        });
        let ptr = if ec.is_null() {
            // SAFETY: box_ptr and the trampoline and ctx are valid for the
            // duration of this call, which runs the SDF before returning. The
            // call returns a new handle.
            owned(unsafe {
                manifold_level_set(
                    Some(trampoline::<F>),
                    box_ptr,
                    edge_length,
                    level,
                    tolerance,
                    ctx_ptr,
                )
            })
        } else {
            // SAFETY: as above, and ec is a valid ExecutionContext pointer
            // borrowed for this call.
            owned(unsafe {
                manifold_execution_context_level_set(
                    ec,
                    Some(trampoline::<F>),
                    box_ptr,
                    edge_length,
                    level,
                    tolerance,
                    ctx_ptr,
                )
            })
        };
        if let Some(payload) = take_stored_panic(&ctx.panic) {
            // SAFETY: ptr came from the call above and is not returned.
            unsafe { manifold_delete_manifold(ptr) };
            // SAFETY: box_ptr came from manifold_box above and is not used again.
            unsafe { manifold_delete_box(box_ptr) };
            std::panic::resume_unwind(payload);
        }
        // SAFETY: box_ptr is valid and no longer needed.
        unsafe { manifold_delete_box(box_ptr) };
        Self { ptr }
    }

    /// Construct a manifold from a signed distance function (SDF), using
    /// sequential (single-threaded) execution.
    ///
    /// Same as [`from_sdf`](Self::from_sdf) but forces sequential evaluation.
    /// Use this when calling from a runtime that prevents parallel execution of
    /// closures (e.g., Python or Ruby runtimes with a GIL).
    #[must_use]
    pub fn from_sdf_seq<F>(
        f: F,
        bounds: ([f64; 3], [f64; 3]),
        edge_length: f64,
        level: f64,
        tolerance: f64,
    ) -> Self
    where
        F: FnMut(f64, f64, f64) -> f64,
    {
        Self::from_sdf_seq_impl(
            f,
            bounds,
            edge_length,
            level,
            tolerance,
            std::ptr::null_mut(),
        )
    }

    /// Sequential [`from_sdf_with_context`](Self::from_sdf_with_context).
    ///
    /// Combines the sequential evaluation of [`from_sdf_seq`](Self::from_sdf_seq)
    /// with progress/cancellation through an
    /// [`ExecutionContext`](crate::ExecutionContext). Added upstream in v3.5.1.
    #[must_use]
    pub fn from_sdf_seq_with_context<F>(
        ctx: &crate::ExecutionContext,
        f: F,
        bounds: ([f64; 3], [f64; 3]),
        edge_length: f64,
        level: f64,
        tolerance: f64,
    ) -> Self
    where
        F: FnMut(f64, f64, f64) -> f64,
    {
        Self::from_sdf_seq_impl(f, bounds, edge_length, level, tolerance, ctx.as_ptr())
    }

    /// Shared body for the sequential SDF constructors. A null `ec` selects
    /// `manifold_level_set_seq`; a non-null `ec` selects the ctx-aware factory.
    fn from_sdf_seq_impl<F>(
        mut f: F,
        bounds: ([f64; 3], [f64; 3]),
        edge_length: f64,
        level: f64,
        tolerance: f64,
        ec: *mut ManifoldExecutionContext,
    ) -> Self
    where
        F: FnMut(f64, f64, f64) -> f64,
    {
        struct Context<'a, F> {
            f: &'a mut F,
            panic: Mutex<Option<PanicPayload>>,
        }

        unsafe extern "C" fn trampoline<F>(
            x: f64,
            y: f64,
            z: f64,
            ctx: *mut std::ffi::c_void,
        ) -> f64
        where
            F: FnMut(f64, f64, f64) -> f64,
        {
            // Catch panics to prevent UB from unwinding through C stack frames.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: ctx was created from a &mut Context and is valid for
                // the call duration.
                let ctx = unsafe { &mut *(ctx as *mut Context<'_, F>) };
                (ctx.f)(x, y, z)
            }));
            match result {
                Ok(distance) => distance,
                Err(payload) => {
                    // Return large positive distance to avoid UB from
                    // unwinding through C, then resume after the FFI call.
                    // SAFETY: ctx was created from a &mut Context below and is
                    // valid for the duration of the manifold_level_set_seq call.
                    let ctx = unsafe { &*(ctx as *const Context<'_, F>) };
                    store_panic(&ctx.panic, payload);
                    f64::MAX
                }
            }
        }

        let mut ctx = Context {
            f: &mut f,
            panic: Mutex::new(None),
        };
        let ctx_ptr = &mut ctx as *mut Context<'_, F> as *mut std::ffi::c_void;
        // SAFETY: manifold_box takes plain values and returns a new handle.
        let box_ptr = owned(unsafe {
            manifold_box(
                bounds.0[0],
                bounds.0[1],
                bounds.0[2],
                bounds.1[0],
                bounds.1[1],
                bounds.1[2],
            )
        });
        let ptr = if ec.is_null() {
            // SAFETY: box_ptr and the trampoline and ctx are valid for the
            // duration of this call, which runs the SDF before returning. The
            // call returns a new handle.
            owned(unsafe {
                manifold_level_set_seq(
                    Some(trampoline::<F>),
                    box_ptr,
                    edge_length,
                    level,
                    tolerance,
                    ctx_ptr,
                )
            })
        } else {
            // SAFETY: as above, and ec is a valid ExecutionContext pointer
            // borrowed for this call.
            owned(unsafe {
                manifold_execution_context_level_set_seq(
                    ec,
                    Some(trampoline::<F>),
                    box_ptr,
                    edge_length,
                    level,
                    tolerance,
                    ctx_ptr,
                )
            })
        };
        if let Some(payload) = take_stored_panic(&ctx.panic) {
            // SAFETY: ptr came from the call above and is not returned.
            unsafe { manifold_delete_manifold(ptr) };
            // SAFETY: box_ptr came from manifold_box above and is not used again.
            unsafe { manifold_delete_box(box_ptr) };
            std::panic::resume_unwind(payload);
        }
        // SAFETY: box_ptr is valid and no longer needed.
        unsafe { manifold_delete_box(box_ptr) };
        Self { ptr }
    }
}

// ── Operator overloads ──────────────────────────────────────────────────

/// `a - b` → Boolean difference.
impl ops::Sub for &Manifold {
    type Output = Manifold;
    fn sub(self, rhs: &Manifold) -> Manifold {
        self.difference(rhs)
    }
}

/// `a + b` → Boolean union.
impl ops::Add for &Manifold {
    type Output = Manifold;
    fn add(self, rhs: &Manifold) -> Manifold {
        self.union(rhs)
    }
}

/// `a ^ b` → Boolean intersection.
impl ops::BitXor for &Manifold {
    type Output = Manifold;
    fn bitxor(self, rhs: &Manifold) -> Manifold {
        self.intersection(rhs)
    }
}

// ── nalgebra convenience methods ─────────────────────────────────────────

#[cfg(feature = "nalgebra")]
impl Manifold {
    /// Apply a 3x3 rotation/scale matrix plus translation.
    ///
    /// Convenience method for users of the `nalgebra` crate. Equivalent to
    /// [`transform`](Self::transform) but accepts nalgebra types directly.
    #[must_use]
    pub fn transform_nalgebra(
        &self,
        matrix: &nalgebra::Matrix3<f64>,
        translation: &nalgebra::Vector3<f64>,
    ) -> Self {
        self.transform(&[
            matrix[(0, 0)],
            matrix[(1, 0)],
            matrix[(2, 0)],
            matrix[(0, 1)],
            matrix[(1, 1)],
            matrix[(2, 1)],
            matrix[(0, 2)],
            matrix[(1, 2)],
            matrix[(2, 2)],
            translation.x,
            translation.y,
            translation.z,
        ])
    }

    /// Split into two halves along a plane (nalgebra types).
    #[must_use]
    pub fn split_by_plane_nalgebra(
        &self,
        normal: &nalgebra::Vector3<f64>,
        offset: f64,
    ) -> (Self, Self) {
        self.split_by_plane([normal.x, normal.y, normal.z], offset)
    }

    /// Trim to the positive side of a plane (nalgebra types).
    #[must_use]
    pub fn trim_by_plane_nalgebra(&self, normal: &nalgebra::Vector3<f64>, offset: f64) -> Self {
        self.trim_by_plane([normal.x, normal.y, normal.z], offset)
    }

    /// Mirror across a plane with the given normal (nalgebra types).
    #[must_use]
    pub fn mirror_nalgebra(&self, normal: &nalgebra::Vector3<f64>) -> Self {
        self.mirror([normal.x, normal.y, normal.z])
    }

    /// Bounding box as nalgebra points.
    #[must_use]
    pub fn bounding_box_nalgebra(&self) -> Option<(nalgebra::Point3<f64>, nalgebra::Point3<f64>)> {
        self.bounding_box().map(|bb| {
            let min = bb.min();
            let max = bb.max();
            (
                nalgebra::Point3::new(min[0], min[1], min[2]),
                nalgebra::Point3::new(max[0], max[1], max[2]),
            )
        })
    }

    /// Create a Manifold from nalgebra Point3 vertices and face indices.
    pub fn from_vertices_and_faces(
        vertices: &[nalgebra::Point3<f64>],
        faces: &[[u32; 3]],
    ) -> Result<Self, CsgError> {
        let vert_props: Vec<f64> = vertices.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
        let tri_indices: Vec<u64> = faces
            .iter()
            .flat_map(|&[i0, i1, i2]| [u64::from(i0), u64::from(i1), u64::from(i2)])
            .collect();
        Self::from_mesh_f64(&vert_props, 3, &tri_indices)
    }

    /// Extract vertices as nalgebra Point3 and faces as `[u32; 3]`.
    ///
    /// # Panics
    ///
    /// Panics if any vertex index exceeds `u32::MAX` (meshes with over 4
    /// billion vertices). Use [`to_mesh_f64`](Self::to_mesh_f64) for u64 indices.
    #[must_use]
    pub fn to_vertices_and_faces(&self) -> (Vec<nalgebra::Point3<f64>>, Vec<[u32; 3]>) {
        let (verts, n_props, indices) = self.to_mesh_f64();
        let vertices: Vec<nalgebra::Point3<f64>> = verts
            .chunks(n_props)
            .map(|c| nalgebra::Point3::new(c[0], c[1], c[2]))
            .collect();
        let faces: Vec<[u32; 3]> = indices
            .chunks(3)
            .map(|c| {
                [
                    u32::try_from(c[0]).expect("vertex index exceeds u32"),
                    u32::try_from(c[1]).expect("vertex index exceeds u32"),
                    u32::try_from(c[2]).expect("vertex index exceeds u32"),
                ]
            })
            .collect();
        (vertices, faces)
    }
}

/// Reserve a block of `n` original IDs for use with manifold tracking.
#[must_use]
pub fn reserve_ids(n: u32) -> u32 {
    // SAFETY: Pure global state operation.
    unsafe { manifold_reserve_ids(n) }
}

/// Version of the linked manifold library as `[major, minor, patch]`.
#[must_use]
pub fn manifold_version() -> [i32; 3] {
    let mut version: [std::ffi::c_int; 3] = [0; 3];
    // SAFETY: version has room for the 3 ints the call writes.
    unsafe { manifold3d_sys::manifold_version(version.as_mut_ptr()) };
    version
}

// ── Internal helpers ────────────────────────────────────────────────────

/// Read polygon data from a ManifoldPolygons handle into Vec<Vec<[f64; 2]>>.
pub(crate) fn read_polygons(poly_ptr: *const ManifoldPolygons) -> Vec<Vec<[f64; 2]>> {
    // SAFETY: poly_ptr is valid. Read-only query.
    let n_polys = unsafe { manifold_polygons_length(poly_ptr) };
    let mut result = Vec::with_capacity(n_polys);

    for i in 0..n_polys {
        // SAFETY: poly_ptr is valid, i is in bounds.
        let n_pts = unsafe { manifold_polygons_simple_length(poly_ptr, i) };
        let mut ring = Vec::with_capacity(n_pts);
        for j in 0..n_pts {
            // SAFETY: poly_ptr is valid, i and j are in bounds.
            let pt = unsafe { manifold_polygons_get_point(poly_ptr, i, j) };
            ring.push([pt.x, pt.y]);
        }
        result.push(ring);
    }

    result
}
