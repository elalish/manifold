# Changelog

Condensed release notes for `manifold3d` (`manifold-csg` before 0.5.0), shipped inside the crate so it is
visible from the vendored dependency (not just on GitHub). Full per-version
migration guides live in zmerlynn/manifold-csg, where the crates came from,
and are linked below.

Watch especially for **behavioral** changes marked below: these compile cleanly
but change output, so the compiler will not catch them for you.

## Unreleased

- New `Manifold::sweep_sections` moves a cross-section along a path while it
  changes its shape.
- New `Manifold::flag_normals` records the first three properties as normals,
  so normals from `set_properties` can follow transforms and booleans.
- **Behavioral:** `smooth_by_normals` no longer transforms normals that aren't
  recorded. If you set normals and transform afterwards, call
  `flag_normals(true)` before the transform. Before, normals set after a
  rotation were rotated twice.
- The crates publish from elalish/manifold. `manifold3d-sys` builds the
  manifold source it carries, with oneTBB, instead of cloning a tagged
  release, so its native build fetches nothing. In a manifold checkout (a
  git or path dependency) it builds that checkout.
- All four crates now carry manifold's version, and pin each other exactly.
  `manifold3d` goes from 0.5.x to manifold's version, and `manifold3d-sys`
  drops the `100 * upstream_patch + n` numbering below. The 4.0.x crates
  still come from zmerlynn/manifold-csg, so the first release from here is
  4.1.0. Depend on
  `manifold3d` with the manifold version you want.
- The crates no longer build for `wasm32-unknown-emscripten`, and
  `manifold3d-sys` no longer passes link flags as `DEP_MANIFOLD_LINK_ARGS`.
  For the browser, use `wasm32-unknown-unknown` with the
  `unstable-wasm-uu` feature.
- For `wasm32-unknown-unknown`, `WASM_CXX_SHIM_LLVM_BIN_DIR` is renamed
  to `MANIFOLD3D_LLVM_BIN_DIR`, and `WASM_CXX_SHIM_LIBCXX_HEADERS` is gone:
  the build takes the libc++ headers from beside the clang++ it finds.
  The old names are ignored. The LLVM search no longer probes the LLVM 18
  and 19 install dirs, and no longer falls back to the `clang++` on PATH.
  Set `MANIFOLD3D_LLVM_BIN_DIR` if LLVM 20 or later is somewhere else.
  It also no longer takes `clang`, `llvm-ar` or `llvm-ranlib` from PATH
  when they are missing beside `clang++`, and fails with a message naming
  the missing tool instead. CMake never found a bare `llvm-ar` or
  `llvm-ranlib` on PATH anyway. A `MANIFOLD3D_LLVM_BIN_DIR` with no
  `clang++` now fails instead of falling back to the standard dirs, and
  so does a relative one or one that is not valid Unicode.
- `manifold3d-sys` no longer routes the C++ build through `sccache` when it
  finds it on PATH, and `MANIFOLD3D_NO_SCCACHE` is gone. To use `sccache`
  (or another launcher), set `CMAKE_C_COMPILER_LAUNCHER=sccache` and
  `CMAKE_CXX_COMPILER_LAUNCHER=sccache` in the environment. CMake caches
  them, and the build script does not rerun when they change, so run
  `cargo clean -p manifold3d-sys` after setting them.
- The pre-0.5.0 names `MANIFOLD_CSG_LIB_DIR` and `MANIFOLD_CSG_LIB_KIND` no
  longer fail the build. They are ignored.
- `MANIFOLD3D_LIB_DIR` and `MANIFOLD3D_LIB_KIND` are gone: `manifold3d-sys`
  always builds manifold from source and can no longer link a prebuilt
  library. The variables are ignored. The crate bundles the manifold and
  oneTBB sources instead (see above).
- `manifold3d-sys`'s license field is now `Apache-2.0 AND MIT AND Zlib
  AND BSD-3-Clause AND Apache-2.0 WITH LLVM-exception`, since some of the
  manifold and oneTBB files it carries are under Zlib or
  BSD-3-Clause. A license checker such as cargo-deny needs those allowed.
- On `wasm32-unknown-unknown`, the build now starts a fresh CMake build when
  the clang++ it uses changes. Before, it could link stale manifold objects
  without an error.
- On `wasm32-unknown-unknown`, the build no longer reads the toolchain's
  `compiler_builtins` to leave out its own `frexp`, `scalbn`, `nextafter`
  and `remquo`. It always defines its weak copies.

## 0.5.1

No source or API changes required. Carried by `manifold3d-sys` 4.0.1,
which still pins manifold v4.0.0. It only changes how the sys crate builds
for `wasm32-unknown-unknown`.

- The `wasm32-unknown-unknown` build no longer clones and builds
  `wasm-cxx-shim`. Rust's `compiler_builtins` already provides `memcpy` and
  friends and most of libm on that target, and the sys crate supplies
  the rest: C headers and a small C++ runtime under `wasm32-uu/`, and
  the C allocator, `abort` and four libm functions in Rust. The first
  build has one fewer clone and CMake project.
- **Behavioral:** on that target manifold now allocates through Rust's
  allocator instead of its own `dlmalloc` heap. Memory manifold frees is
  reusable by Rust and the other way round, and a `#[global_allocator]` you
  set covers manifold too. The C names (`malloc`, `free`, `abort`,
  `fprintf`, `stderr` and the four libm functions) are weak, so a
  program's own strong definitions win with no link error. Replace
  `malloc` and `free` together. C++ `new` and `delete` keep using Rust's
  allocator unless you replace them too (they are weak as well).
- **Behavioral:** libc++ now runs in its "fast" hardening mode on that
  target, so an out-of-bounds access through a libc++ container or view
  (for example `std::vector`'s `operator[]`) traps instead of reading past
  the end. manifold's own `Vec` is not checked. Other targets are
  unchanged.
- The sys crate defines only the C functions manifold links. The shim's
  `calloc`, `realloc`, `printf`, `stdin`, `stdout` and the rest of its
  libc are gone, so other C code in the same wasm that used them needs its
  own.
- When the toolchain's `compiler_builtins` already defines `frexp`,
  `scalbn`, `nextafter` or `remquo`, the build uses its copy and leaves
  ours out, so no symbol is defined twice. If the build cannot find
  `compiler_builtins`, it keeps ours and prints a warning.
- `manifold3d-sys`'s license field is now `Apache-2.0 AND MIT AND
  Apache-2.0 WITH LLVM-exception`. For this target it ships C headers
  trimmed from musl (MIT) and files adapted from libc++ (LLVM exception),
  now with their license texts. The other three crates stay
  Apache-2.0. A license checker such as cargo-deny needs MIT and
  `Apache-2.0 WITH LLVM-exception` allowed.
- The `WASM_CXX_SHIM_LLVM_BIN_DIR` and `WASM_CXX_SHIM_LIBCXX_HEADERS`
  environment variables keep their names and meaning.

## 0.5.0

Carried by `manifold3d-sys` 4.0.0, which pins manifold v4.0.0. See the
[migration guide](https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.4.2_TO_0.5.0.md).

### Renamed

- The license is Apache-2.0 only, matching upstream manifold, for all four
  crates (sys from 4.0.0). Earlier releases keep Apache-2.0 OR MIT.
- The code moves to `manifold3d` and `manifold3d-sys`, matching upstream's
  PyPI name. `manifold-csg` and `manifold-csg-sys` keep shipping as facades
  that re-export them at the same versions, so `manifold-csg = "0.5"` still
  works. Rename `manifold_csg::` to `manifold3d::` to use the new name.
- The sys crate moves to 4.0.x and numbers its patch as
  `100 * upstream_patch + n`: upstream 4.0.0 is `4.0.0`, a binding fix on it
  `4.0.1`, upstream 4.0.1 `4.0.100`. Depend on it as `~4.0`.
- 0.4.x and 0.5.0 cannot share one dependency graph. Both sys lines
  declare `links = "manifold"`, so Cargo refuses to resolve a graph with
  `manifold-csg-sys` 3.5.x and `manifold3d-sys` 4.0.x. Upgrade every
  dependent together. Before upgrading, `cargo tree -i manifold-csg-sys@3.5`
  lists them. Once the graph fails to resolve, `cargo tree` cannot run.
- Emscripten users who read `DEP_MANIFOLD_LINK_ARGS` need a direct
  `manifold3d-sys` dependency. The `manifold-csg-sys` facade has no `links`
  key, so Cargo does not pass the variable through it.
- The build env vars are renamed: `MANIFOLD_CSG_LIB_DIR` is now
  `MANIFOLD3D_LIB_DIR`, `MANIFOLD_CSG_LIB_KIND` is now
  `MANIFOLD3D_LIB_KIND`, and `MANIFOLD_CSG_NO_SCCACHE` is now
  `MANIFOLD3D_NO_SCCACHE`. There is no fallback. If an old name is set, the
  build fails with a message naming the new one, so an upgrade never quietly
  builds the bundled C++ instead of linking your library.

### Removed or changed API (fails to compile)

- Gone, because upstream removed them:
  - `FillRule::Negative`. Reverse the contours and use
    `FillRule::Positive` for the same result. `EvenOdd`, `NonZero` and
    `Positive` work as before.
  - `CrossSection::compose`. For disjoint pieces,
    `CrossSection::batch_union` gives the same result.
  - `Manifold::compose`. Use `batch_union`.
  - `Manifold::smooth_f32`, `smooth_f64`, `smooth_f64_with_context` and
    `smooth_out`. Use `smooth_by_normals`, or supply tangents through
    `MeshGL`.
  - `Manifold::set_tolerance` / `get_tolerance` (see `with_precision`
    under New), and `MeshGL::tolerance` / `MeshGL64::tolerance`.
- Gone, as 3.x leftovers: `Rect2` and `CrossSection::bounds_rect2` (use
  `bounds`, which returns a `Rect`), and `MeshGL::new_with_tangents` /
  `MeshGL64::new_with_tangents` (use `new_with_options` with
  `MeshGLOptions::new().halfedge_tangents(..)`, or `MeshGL64Options` for
  `MeshGL64`).
- Circular quality is per call. `sphere`, `cylinder`, `revolve`,
  `CrossSection::circle` and `offset` take `impl Into<CircularQuality>`, so
  a plain segment count still compiles. The global setters
  (`set_circular_segments`, `set_min_circular_angle`,
  `set_min_circular_edge_length`, `reset_to_circular_defaults`) and
  `get_circular_segments` are gone. Use `CircularQuality::segments_for`.
- `calculate_normals` and `smooth_by_normals` lost their property index.
  The `to_mesh*_with_normals` and `to_meshgl*_with_normals` getters are
  gone. Call `calculate_normals`, then the plain getter. A mesh that
  brings its own normals marks them with bit 1 of `run_flags` instead, so
  transforms rotate them.
- `Manifold::as_original` takes an `id`. Pass `-1` for the old behavior
  (a new unique ID), or `0` to match all default manifolds.
- `MeshGL::merge` / `MeshGL64::merge` take a `tolerance`. Pass `0.0` for
  the old behavior (the bounding-box baseline).
- `RayHit` has a new `crossing` field (`+1` entering the solid, `-1`
  leaving) and is now `#[non_exhaustive]`, so code that built a `RayHit`
  with a struct literal no longer compiles. Results only ever come from
  `Manifold::ray_cast`.

### Behavioral (compiles, output changes)

Precision and tolerance:

- A manifold built from a `MeshGL64` (including `from_mesh_f64`) gets
  `1e-12` relative precision, as before. One built from a `MeshGL`
  (`from_mesh_f32`) and every built shape (`cube`, `sphere`, `extrude`,
  `revolve`, ...) get `f32::EPSILON` (about `1.2e-7`). A boolean uses the
  smallest precision of its non-empty inputs (3.x used the largest
  tolerance), so booleans of primitives alone now treat faces within float
  precision as coplanar and can give fewer triangles. Call
  `.with_precision(Manifold::MIN_RELATIVE_PRECISION)` on one input to keep
  the old result.
- `CrossSection::simplify` raises every tolerance to a floor that scales
  with the largest absolute coordinate, so `simplify(0.0)` no longer
  removes nothing, and large geometry loses more near-collinear vertices.
  `1e-6`, the 3.x default, gives the 3.x result only where the floor is
  smaller (coordinates below about `5e5`). The parameter is renamed
  `tolerance`, matching the C API.
- `CrossSection::simplify` re-applies the fill rule when it removes
  vertices, so a coarse simplify no longer leaves self-overlapping
  contours.
- `Manifold::simplify` uses upstream's new decimation, so the same
  tolerance keeps a different set of vertices, usually fewer. Surfaces
  still move by less than the tolerance.

Segment counts:

- A sphere's segment count rounds up to a multiple of 4. A count set with
  0.4's `set_circular_segments` rounded down for spheres, so moving it to
  a per-call count can add segments: 10 gave 8 and now gives 12.
- A segment count passed to a partial `revolve` is now a full-circle
  count, so the sweep gets that fraction of it, rounded up. It used to be
  the number of divisions across the arc: `revolve(&cs, 16, 90.0)` built
  16 divisions and now builds 4. Use `CircularQuality::for_divisions` for
  the old meaning. Partial revolves at the default quality now round their
  division count up instead of down.

Mesh layout and IDs:

- Normals always go in MeshGL property channels 3-5, right after
  position. The old index counted from after position, so the common
  `calculate_normals(3, ..)` put them in channels 6-8. Only an old index
  of 0 matches the new layout.
- Primitives (`cube`, `sphere`, ...) now start with original ID 0 instead
  of a unique one, so after a boolean their faces share a run and can
  merge. Call `as_original(-1)` on an input to keep it in its own run.
- `MeshGL::face_id` / `MeshGL64::face_id` are empty unless the input
  carried face IDs. Upstream no longer fills them from its coplanar-face
  calculation.
- Input face IDs above `i32::MAX` (`2147483647`) now fail construction with
  `InvalidConstruction`, for `MeshGL` and `MeshGL64` alike.
- `Manifold::warp` and `Manifold::warp_batch` drop smoothing tangents and
  recorded-normal run flags, so later refinement does not use directions
  from the old surface. Property values, including earlier normals, are
  kept. Call `calculate_normals` and `smooth_by_normals` after warping to
  smooth again, or use `transform` for an affine change that should keep
  them.
- `RayHit::face_id` is now a `u32` input face ID (as in
  `MeshGL::face_id`), not an internal triangle index, and the new
  `RayHit::original_id` names the input mesh. Both are 0 for an untracked
  primitive.
- Building a manifold from a mesh keeps degenerate triangles and redundant
  coplanar vertices. Call the new `Manifold::remove_degenerates` to clean
  them as 0.4 did.
- `Manifold::decompose` keeps an enclosed void with the shell around it,
  so a hollow solid is one piece. 3.x returned the void as a separate,
  inside-out manifold.
- `CrossSection` uses manifold's own 2D engine instead of Clipper2. Areas
  match, but vertex order and count can differ.

Errors and empty results:

- `extrude` and `revolve` of an empty profile, and `trim_by_plane` of an
  empty manifold, give an empty manifold with no error instead of
  `InvalidConstruction` or `NonFiniteVertex`. Check `is_empty()`.
- These used to be clamped or ignored and now give `InvalidConstruction`:
  a negative `scale_x` / `scale_y` in `extrude_with_options` (it was
  clamped to 0), a zero or non-finite `mirror` normal (it gave an empty
  manifold), a zero or non-finite plane in `split_by_plane` /
  `trim_by_plane`. A non-finite point in `hull_pts` gives
  `NonFiniteVertex`.
- `Manifold::revolve` treats a zero or non-finite angle as invalid input,
  so `status()` returns an error where it used to return an empty
  manifold. It revolves the other way for a negative angle, and handles
  small angles that used to give an empty result.
- `CsgError`'s message for a manifold3d status now includes upstream's
  text for the code, for example
  `manifold3d status NotManifold: Not manifold`. Match the code, not the
  text.

Other:

- `to_obj` writes coordinates in scientific notation with 16 digits after
  the decimal point, and an empty manifold's header says `epsilon = -1`.
- An `ExecutionContext` reused for a call that evaluates no booleans (a
  query on an already evaluated manifold) keeps the progress of its last
  evaluation. It used to reset. A new context reads `1.0`.
- Upstream kernel fixes change output for some inputs:
  `calculate_curvature` (finite for nearly collinear or zero-length edges,
  obtuse dihedral angles kept), `CrossSection::offset` with `Miter` /
  `Square` joins and very short edges, `cylinder` with an extreme taper
  ratio, `CrossSection::mirror` with a tiny or huge normal, `hull` /
  `hull_pts` on near-coplanar points, `min_gap` at large or small model
  scales, boolean triangle orientation cleanup, `cube` and `square` with
  tiny positive sizes (kept, where they used to come out empty),
  refinement of faceted or mixed smooth meshes after they are joined,
  winding and normals under extreme reflecting transforms, and `level_set`
  with very large opposite samples.

### New

- Relative precision is per manifold. `Manifold::with_precision` sets it
  for later operations, `Manifold::precision` reads it, and
  `Manifold::MIN_RELATIVE_PRECISION` (`1e-12`) is the floor.
- `CircularQuality`, and the `run_transform`, `run_flags` and `face_id`
  builders on `MeshGLOptions` / `MeshGL64Options`.
- `Manifold::warp_batch` and `CrossSection::warp_batch`, which call the
  closure once with every vertex instead of once per vertex.
- `Manifold::winding_number`, `CrossSection::winding_number`,
  `Manifold::remove_degenerates` and `manifold_version`.

### Raw sys

- `manifold_meshgl_options_init` and `manifold_meshgl64_options_init`,
  `const fn` versions of the `static inline` helpers in `types.h`, which
  have no symbol to link.

## 0.4.2

No source or API changes required. Carried by `manifold-csg-sys` 3.5.106,
which pins manifold3d v3.5.5 (v3.5.4 was never released on its own here).

- **Behavioral:** upstream v3.5.5 rejects out-of-range input that used to
  crash or read/write out of bounds. Calls that did that now return an
  error status or an unchanged result instead:
  - `MeshGL::merge` / `MeshGL64::merge` return the mesh unchanged when a
    merge or triangle index is out of range (this crate only checks that
    the merge vectors have equal length).
  - `smooth_by_normals` with a negative `normal_idx` returns an invalid
    manifold. Channels past `num_prop` count as missing normals.
  - `from_sdf` with non-finite `bounds` or a non-positive `edge_length`
    returns an empty manifold with `InvalidConstruction`. Inverted
    `bounds` are not an error: the C API puts the corners in order.
    A grid too large to index returns `ResultTooLarge`.
  - `extrude` with a non-finite height, twist or scale returns an invalid
    manifold.
  - `set_properties`, `calculate_normals` and `calculate_curvature` return
    `ResultTooLarge` when the property array would not fit in an `int`.
- **Behavioral:** `extrude`, `revolve` and triangulation now skip contours
  with fewer than 3 points instead of passing them to the triangulator.
- Building a `Manifold` from a mesh with an odd number of halfedges (e.g.
  after degenerate triangles were dropped) is now rejected as not manifold
  instead of following an uninitialized pair index.
- v3.5.4 itself only changed upstream's JavaScript bindings
  (`-sDYNAMIC_EXECUTION=0`, `-sEMBIND_AOT`), which we never build.
- Build fix: the bundled manifold3d C++ build now respects cargo's job
  limit (`-j`, `CARGO_BUILD_JOBS`), or `CMAKE_BUILD_PARALLEL_LEVEL` if set.
  It used to run the native build tool with no limit (`make -j` on Unix),
  compiling every ready source file at once, which could run a small
  machine or CI runner out of memory on a clean build.

## 0.4.1

Additive; no changes required.

- Upstream pin moved to manifold3d v3.5.3. It fixes degree-based angle
  reduction on Windows ARM64, where the `std::remquo` path in `sind` gave
  wrong results. Everything built on it was affected on that target:
  `rotate`, `cylinder`, `circle`, `revolve`, and `extrude`'s twist.
  Upstream's regression case extrudes a unit square to height 10 and got a
  volume of 11.67 instead of 10. No other platform is affected, and there
  is no C API change, so no source or API changes here. Carried by
  `manifold-csg-sys` 3.5.105.
- Bound `MeshGL::backside` / `has_normals` and the `MeshGL64` equivalents.
  These decode the per-run flag bits (bit 0 backside, bit 1 normals-in-props)
  that `run_flags` returns raw, and had been in upstream's C header, unbound,
  since manifold3d v3.5.0. `run_flags` now documents the bit layout too.
- `Manifold::batch_boolean` is public, matching `CrossSection::batch_boolean`.
  It is the only way to reach `OpType::Intersect` in batch; `batch_union` and
  `batch_difference` are unchanged.
- Documented `to_meshgl` and `to_meshgl_with_normals` as lossy. They perform
  the same f64 -> f32 narrowing that `to_mesh_f32` already warned about, and
  are what it calls. Same for `smooth_f32` on the input side.

## 0.4.0

**If you do not enable the `nalgebra` feature, this release changes nothing
for you.** No API changed, no behavior changed, and the manifold3d pin is the
same as 0.3.4. It is a minor bump only because of the dependency change below.
`nalgebra` is not a default feature, so unless you opted into it, upgrading is
a version-number change and nothing else.

Full guide: <https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.3.4_TO_0.4.0.md>

For users of the `nalgebra` feature:

- **Dependency (compile-breaking):** the optional `nalgebra` dependency moved
  from `0.34` to `0.35`, and your own `nalgebra` has to move with it.
  `nalgebra::Vector3<f64>` and `Point3<f64>` appear in the
  `Manifold::*_nalgebra` signatures, so cargo has to resolve one shared copy.
  Stay on 0.34 and you get two, whereupon your vectors are a different type
  from the ones these methods take. The error says so directly ("there are
  multiple different versions of crate `nalgebra` in the dependency graph"),
  so it should not cost you any debugging. The fix is `nalgebra = "0.35"` in
  your own manifest.
- Enabling the feature now requires Rust 1.89 (nalgebra 0.35's floor, up from
  0.34's 1.87). The crate's own `rust-version` stays `1.85`, which remains the
  floor without the feature.

Unchanged for everyone: the manifold3d pin, so `manifold-csg-sys` stays at
3.5.104.

## 0.3.4

- Ships `LICENSE-APACHE` and `LICENSE-MIT` inside the crate. They lived only at
  the repo root, outside every crate directory, so no published version back to
  0.1.x actually carried the license text the `license` field points at.
- Renamed the `segments` parameter to `circular_segments` on
  `Manifold::cylinder`, `Manifold::sphere`, and `CrossSection::circle`, to
  match the C API and the sibling methods that already used that name. Rust
  has no named arguments, so this changes only docs and IDE hints, not calls.
- Declares `rust-version = "1.85"`. The workspace has stated this MSRV all
  along, but no crate inherited it, so it never reached the published
  metadata. Cargo can now report an actionable error (and pick MSRV-compatible
  dependencies) instead of failing mid-compile on an older toolchain.
- Documented `to_mesh_f32` and `to_mesh_f32_with_normals` as lossy. The kernel
  holds geometry in f64 and these narrow on the way out; only the f32 *input*
  path carried that warning before.
- Upstream pin moved to manifold3d v3.5.2. It drops deferred deallocation:
  large buffer frees used to be enqueued on a low-priority background TBB
  arena, and are now freed synchronously. Upstream made the change to address
  a downstream report from Blender. No C API change, so no source or API
  changes here. Carried by `manifold-csg-sys` 3.5.104.

## 0.3.3

- Build fix: link `libc++` (not `libstdc++`) on all Apple platforms, not just
  macOS. iOS / tvOS / watchOS / visionOS builds previously failed to link
  because Apple SDKs ship only libc++. Detection now keys on the target vendor
  (`CARGO_CFG_TARGET_VENDOR == "apple"`) rather than an OS allow-list. Carried
  by `manifold-csg-sys` 3.5.103; thanks to #52 for the original macOS-list fix.
  No source or API changes.

## 0.3.2

- Added `Manifold::slice_to_cross_section_with_fill_rule(height, fill_rule)`.
  The existing `slice_to_cross_section` keeps defaulting to `FillRule::Positive`;
  the new method lets you pick `EvenOdd` / `NonZero` / `Negative` for slices
  whose contour orientation you do not control. Additive; no changes required.

## 0.3.1

- Added the offline / bring-your-own-manifold build hatch
  (`MANIFOLD_CSG_LIB_DIR`) and bumped the upstream pin to manifold3d v3.5.1,
  plus `Manifold::*_with_context` constructors. Additive; no changes required.

## 0.3.0

Full guide: <https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.2.0_TO_0.3.0.md>

- **Behavioral (silent):** the default fill rule flipped from `EvenOdd` to
  `Positive` in `CrossSection::from_polygons` and `Manifold::slice_to_cross_section`.
  Code compiles unchanged but the filled region can differ for self-intersecting
  or non-positively-oriented contours. To restore the old behavior, pass
  `FillRule::EvenOdd` to the `*_with_fill_rule` variant. (In 0.3.0 and 0.3.1,
  `slice_to_cross_section` had no such override; 0.3.2 adds
  `slice_to_cross_section_with_fill_rule`.)
- **API (compile-breaking):** `CrossSection::from_simple_polygon` dropped its
  `fill_rule` parameter (use `from_simple_polygon_with_fill_rule` for a
  non-default rule); status/mesh accessors moved to `Result`-returning forms;
  and `CsgError::EmptyMesh` was removed. These surface as compile errors.

## Earlier

- 0.1.8 -> 0.2.0: <https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.1.8_TO_0.2.0.md>
- from 0.0.6: <https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_FROM_0.0.6.md>
