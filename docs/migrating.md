# Migrating

This page lists the changes you need to make when you upgrade Manifold. The newest version comes first.

## 3.x to 4.0

These are the changes from 3.5.5 to 4.0 that need your attention. New features and bug fixes are in the release notes.

- C++ names are used throughout. Python uses snake_case and JS camelCase, unless noted.
- **Silent** changes still build and run, but give a different result. They are marked with (silent).
- Search your code for the old name in backticks to find what to change.

### Core API

These apply in every language.

#### Major changes

Normals: these now always live in the same property channels, so models are easier to merge and their normals update automatically as transforms apply.
- (silent) `CalculateNormals` and `SmoothByNormals` lost their `normalIdx` argument. `CalculateNormals(0)` now means `minSharpAngle = 0`, so every edge is sharp. Use `CalculateNormals()`.
- `GetMeshGL(normalIdx)` and `to_mesh(normalIdx)` lost the argument too. Normals are always property channels 3 to 5.
- (silent) Normals you set yourself, with `SetProperties` or in an input MeshGL, are plain properties and don't follow transforms. Only normals from `CalculateNormals`, or runs with the `runFlags` value 2 bit set, do. From 4.1, call `FlagNormals(true)` after `SetProperties` and before a transform to make yours follow it.
- (silent) From 4.1, `SmoothByNormals` reads normals that aren't flagged as they are. 4.0 first applied the mesh's earlier transforms to them, so normals you wrote after a rotation were rotated twice.
- (silent) `Warp` and `WarpBatch` clear smoothing tangents and recorded-normal flags, so later refinement does not use directions from the old surface. All property values, including previous normals, stay intact. Call `CalculateNormals()` and `SmoothByNormals()` after warping to restore smoothing, or use `Transform()` for an affine change that should preserve it.

Tracking: untracked meshes clean up coplanar geometry better, so that is now the default, and tracking is opt-in for those who need it.
- (silent) Shapes and imported meshes no longer get their own `OriginalID()`. Call `AsOriginal()` on each input you want to trace.
- (silent) Output `MeshGL::faceID` is empty unless an input set `faceID`. Set `faceID` on your input meshes if you read it.
- (silent) So a ray hit maps back to your own mesh, `RayHit::faceID` is the input mesh's `faceID`, not a triangle index. The new `originalID` says which input was hit.

Precision: each Manifold now carries a precision that matches its data, so float input isn't held to a precision it doesn't have.
- (silent) Precision is per Manifold, not 1e-12 of the largest coordinate. MeshGL input and built shapes get float precision, about 1.2e-7, so Booleans can merge more and give fewer triangles. For 1e-12, build from `MeshGL64` (`Mesh64` in Python and JS), or call `WithPrecision(kMinRelativePrecision)` on one input of each Boolean. MeshGL doesn't store precision, so a Manifold rebuilt from `GetMeshGL()` gets float precision again.
- `SetTolerance`, `GetTolerance` and `MeshGL::tolerance` are gone. To remove detail now, use `Simplify(t)`. For later operations to merge within `t`, call `WithPrecision(t / scale)` on every input, where `scale` is the largest absolute bounding box coordinate. To merge mesh vertices, use `Merge(t)`. `GetPrecision()` replaces `GetTolerance()` (`tolerance()` in JS).

Circular quality: global settings could leak between nested Manifold-based libraries, or race when threaded, so quality is now passed to each call.
- `Quality::SetCircularSegments` and the other globals, and `DEFAULT_SEGMENTS`, `DEFAULT_ANGLE` and `DEFAULT_LENGTH`, are gone. Pass a `CircularQuality` to each call instead, such as `Sphere(r, {64})`. In C++ write `{32}` for a segment count and `{}` for the default. Python and JS still take an int.
- (silent) So a partial revolve matches the same part of a full one, a segment count on a partial `Revolve` counts per full circle, so `Revolve(polys, {30}, 90)` makes 8 divisions where 3.x made 30. Use `CircularQuality::ForDivisions(30, 90)` (`forDivisions` in JS) to keep 30.
- `GetCircularSegments(r)` becomes `quality.SegmentsFor(r)`, or `segmentsFor(r, quality)` in JS.

Other:
- (silent) So a profile that shrinks to nothing gives an empty part instead of an error, empty input now gives an empty result. This covers `Extrude` and `Revolve` of empty or vanishing profiles, `Revolve` of contours all at negative X, `TrimByPlane` of an empty Manifold and `LevelSet` over an empty box. Check `IsEmpty()` instead of `InvalidConstruction` or `NonFiniteVertex`.
- (silent) `MeshGL::Merge()` is now const, so it works on a mesh you can't change. It returns a merged copy and leaves the mesh alone. Write `mesh = mesh.Merge()`. In Python and JS `if mesh.merge():` is always true, so compare `mergeFromVert` lengths instead.
- (silent) For speed, since many inputs have no degenerate triangles, `Manifold(mesh)` keeps them. Call `RemoveDegenerates()` to clean them as 3.x did.

#### Removed APIs

- `Compose` becomes `BatchBoolean(parts, OpType::Add)`, or `union(parts)` in JS.
- `FillRule` is gone. The 4.0 constructor uses the positive fill rule only. Use `CrossSection::EvenOdd(polys)` or `CrossSection::NonZero(polys)` for the others. For `Negative`, reverse every contour.
- `Smooth(mesh)` becomes `Manifold(mesh).CalculateNormals(180).SmoothByNormals()`, and `SmoothOut(angle)` becomes `CalculateNormals(angle).SmoothByNormals()`. Results can differ where sharp edges meet. The `Smoothness` type is gone, and `minSmoothness` above 0 and per-edge sharpness have no replacement. Write `halfedgeTangent` yourself, as `samples/src/scallop.cpp` does.
- `ExecutionContext::Smooth` is gone. Use `FromMeshGL`, then the calls above.
- `ExecutionParams::cleanupTriangles` had no effect. Delete it.

#### Minor changes

- (silent) `CrossSection::Simplify()` with no argument scales its tolerance with the coordinates. Pass `1e-6` for the 3.x default.
- (silent) CrossSection uses Manifold's own 2D engine instead of Clipper2. Areas match, but vertex order and count can differ.
- (silent) `Decompose()` keeps internal voids with their parent instead of splitting them off.
- (silent) A sphere's segment count rounds up to a multiple of 4. 3.x rounded the global count down.
- (silent) Error messages use the same text in every language. Match the error code, not the text. `ToString(status)` is in every build and returns `const char*`.

### Python and JS

- Calls raise or throw `ManifoldError` instead of returning an errored Manifold. Booleans, transforms, `TrimByPlane`, `WithContext`, `Status` and most CrossSection methods don't throw. Queries such as `IsEmpty` and `Volume` check their input, so `(a ^ b).is_empty()` on an errored result raises. A cancel raises `ManifoldCancelled` in Python and gives `code` `'Cancelled'` in JS.
- (silent) `str(Error.NotManifold)` is `"Not manifold"`. Use `.name` in Python and `e.code` in JS.

Python:
- Keyword arguments are snake_case and descriptive. The old ones raise a TypeError. Positional calls are unaffected.
  - `translate(t=)` -> `v=`, `rotate(v=)` -> `degrees=`, `mirror(v=)` and `CrossSection.mirror(ax=)` -> `normal=`, `CrossSection.scale(scale=)` -> `v=`
  - `crossSection=` -> `cross_section=`, `level_set(f=, edgeLength=)` -> `sdf=, edge_length=`, `set_properties(new_num_prop=, f=)` -> `num_prop=, prop_func=`
  - `hull_points(pts=)` -> `points=`, `circular_segments=` -> `quality=`, `CrossSection.simplify(epsilon=)` -> `tolerance=`
- (silent) `Mesh.run_transform` is (n, 3, 4), not (n, 4, 3). Convert old arrays with `np.swapaxes(old, 1, 2)`.
- On `Mesh` and `Mesh64`, `merge_from_vert`, `merge_to_vert`, `run_index`, `run_original_id`, `run_flags` and `face_id` now return read-only NumPy arrays instead of lists.
- (silent) `project()` no longer simplifies. Add `.simplify(1e-6)` for the 3.x result.
- `level_set` no longer sorts its bounds. Pass the minimum corner first.
- `Mesh(tolerance=)` is gone, as above.

JS:
- (silent) JS ignores extra arguments, so old calls still run. Check `calculateNormals(0, ...)`, `smoothByNormals(idx)`, `getMesh(idx)`, `new CrossSection(polys, 'EvenOdd')` and `new Mesh({tolerance})`.
- `Manifold.ofMesh` and `CrossSection.ofPolygons` are gone. Use `new Manifold(mesh)` and `new CrossSection(polys)`.
- `RayHit.faceID` is a number, not a BigInt.

### ManifoldCAD

- ManifoldCAD is its own npm package. Imports of `manifold-3d/manifoldCAD`, `manifold-3d/manifold-gltf` and `manifold-3d/lib/...` become `manifold-cad/...`. The `manifold-cad` command comes from that package. Models in the editor or CLI still resolve the old path.
- The globals `setCircularSegments`, `setMinCircularAngle`, `setMinCircularEdgeLength` and `resetToCircularDefaults`, and the matching getters, are gone. Pass a quality, such as `Manifold.sphere(10, {minAngle: 2})`.
- An error stops the model, and the CLI exits with code 1. 3.x exported an empty model.
- (silent) In `setMaterial`, `NORMAL` always reads channels 3 to 5 and the other attributes follow it.
- (silent) The `importManifold` tolerance is in world units, not mesh units.
- (silent) `cleanup()` deletes every Manifold and CrossSection the module made, including ones made with `new`.

### C API

The C API follows the core changes, plus these:

- Functions no longer take a caller-allocated `void* mem`. Every function that returns `T*` allocates it, and `manifold_delete_<type>` frees it. `manifold_alloc_*`, `manifold_*_size` and `manifold_destruct_*` are gone.
- **Old compilers can accept some old calls with only a warning, then crash or misbehave. Build with `-Werror=int-conversion`.** `manifold_as_original(mem, m)` becomes `manifold_as_original(m, -1)`. `manifold_sphere(r, 32)` and the other circular factories take a `ManifoldCircularQuality*` or NULL, not a count.
- MeshGL and triangulation array getters return `const` pointers that are valid while the mesh lives.
- `manifold_split`, `manifold_split_by_plane`, `manifold_manifold_vec_get`, `manifold_cross_section_vec_get` and `manifold_polygons_get_simple` return new objects. Delete them.
- Start MeshGL options from `manifold_meshgl_options_init()` or `manifold_meshgl64_options_init()`. A zeroed struct aborts.
- `ManifoldRayHit::face_id` is 32 bits, and `original_id` and `crossing` are new.
- Renamed: `manifold_cross_section_warp_context` -> `manifold_cross_section_warp`, `MANIFOLD_VERTEX_INDEX_OUT_OF_BOUNDS` -> `MANIFOLD_VERTEX_OUT_OF_BOUNDS`, `manifold_get_meshgl_w_normals` -> `manifold_get_meshgl`, and the same for the 64 forms. The fill rule constructors become `manifold_cross_section_even_odd_polygons` and `_non_zero_polygons`, plus their `_simple_polygon` forms.
- `manifold_meshgl_merge(mem, m)` becomes `manifold_meshgl_merge(m, 0)`, and the same for `manifold_meshgl64_merge`.
- `manifold_compose` becomes `manifold_batch_boolean` with `MANIFOLD_ADD`, and likewise for CrossSection.
- (silent) `manifold_cross_section_simplify(cs, 0)` uses a tolerance from the coordinates, not 0.
- `ManifoldIVec3`, `ManifoldVec4` and `ManifoldProperties` are gone.

### Build

- CrossSection is always built, and Clipper2 is no longer a dependency. `MANIFOLD_CROSS_SECTION`, `MANIFOLD_CROSS_SECTION_BACKEND` and `MANIFOLD_USE_BUILTIN_CLIPPER2` are gone, so a downstream `if(MANIFOLD_CROSS_SECTION)` is false.
- pkg-config no longer adds `-std=c++17`. Set C++17 or later yourself.

### For automated upgrades

1. On 3.x, save the volume, surface area and genus of each test model, plus any IDs your code reads. Triangle counts and vertices change with the new precision and 2D engine, so don't compare them.
2. Search for every old name above. Note the 4.0 code for each hit, or why it doesn't apply.
3. Upgrade, build (C with `-Werror=int-conversion`) and fix the errors. Python and JS find some only when the call runs.
4. Apply the notes from step 2, and handle new `ManifoldError`s.
5. Compare with step 1, allowing small relative differences in volume and area. Every larger difference should match a (silent) item or the release notes.
