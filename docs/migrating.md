# Migrating

This page lists the changes you need to make when you upgrade Manifold. The newest version comes first.

## 3.x to 4.0

This section covers the changes from 3.5.5 to 4.0 in C++, Python, JS and ManifoldCAD, plus a short [C section](#c-api). It lists only changes that need your attention. New features and bug fixes are in the release notes.

A change is **loud** if old code fails to build, or throws or aborts at the call. It is **silent** if old code runs and gives a different result, or if the obvious 4.0 rewrite does. Silent changes give no warning, so they come first.

The text uses C++ names. Python uses the same names in snake_case and JS in camelCase, unless a snippet shows otherwise. In the checklist, "all" means C++, C, Python and JS, and ManifoldCAD follows JS.

Snippets are fragments. `m`, `a` and `b` are Manifolds, and `cs` is a CrossSection. `mesh` is a `MeshGL` (`Mesh` in Python and JS), and `polys` is a list of contours. Each snippet shows the 3.x code, if there is any, then the 4.0 code.

### Checklist

Each row links to its section. The "Search for" column lists text that finds the old code for silent changes and for loud ones that show up only at run time. The compiler finds the rest. An entry in italics has no search text. It says how the change shows up instead.

| 3.x | 4.0 | Languages | Kind | Search for |
| --- | --- | --- | --- | --- |
| [`CalculateNormals(0)`](#normals) | `CalculateNormals()` | C++, Python, JS | silent | `CalculateNormals(`, `calculate_normals(`, `calculateNormals(` |
| [JS `getMesh(idx)`, `smoothByNormals(idx)`](#normals) | drop the argument | JS | silent | `getMesh(`, `smoothByNormals(` |
| [Normals you set yourself follow transforms](#normals) | they are plain properties unless flagged | all | silent | `SetProperties`, `set_properties`, `setProperties`, `runFlags`, `run_flags` |
| [`RayHit::faceID` is a triangle index](#ray-hits) | it is the input's faceID | all | silent | `RayCast`, `ray_cast`, `rayCast` |
| [Every shape has its own `OriginalID()`](#original-ids-and-face-ids) | call `AsOriginal()` on inputs you trace | all | silent | `OriginalID`, `original_id`, `originalID` |
| [Output `MeshGL::faceID` is always filled](#original-ids-and-face-ids) | empty unless an input set it | all | silent | `faceID`, `face_id` |
| [Precision is 1e-12 of the largest coordinate](#precision) | MeshGL input and built shapes use float precision | all | silent | *Boolean results have fewer triangles* |
| [`Revolve(polys, 30, 90)` makes 30 divisions](#circular-quality) | `CircularQuality::ForDivisions(30, 90)` | all | silent | `Revolve(`, `revolve(` |
| [A global segment count rounds down for spheres](#circular-quality) | a per-call count rounds up | all | silent | `SetCircularSegments`, `set_circular_segments`, `setCircularSegments` |
| [`mesh.Merge()` merges in place](#meshgl-merge) | `mesh = mesh.Merge()` | C++, Python, JS | silent | `Merge(`, `.merge(` |
| [`Manifold(mesh)` cleans degenerate triangles](#degenerate-triangles-on-import) | `Manifold(mesh).RemoveDegenerates()` | all | silent | *imported meshes keep zero-area triangles* |
| [`CrossSection::Simplify()` uses 1e-6](#crosssection) | `Simplify(1e-6)` | all | silent | `Simplify()`, `simplify()`, `cross_section_simplify(` |
| [Python `project()` simplifies](#python) | `project().simplify(1e-6)` | Python | silent | `.project(` |
| [JS `new CrossSection(p, 'EvenOdd')`](#crosssection) | `CrossSection.evenOdd(p)` | JS | silent | `CrossSection(`, `'EvenOdd'`, `"EvenOdd"`, `'NonZero'`, `"NonZero"`, `'Negative'`, `"Negative"` |
| [CrossSection uses Clipper2](#crosssection) | CrossSection uses Manifold's own engine | all | silent | *tests that compare 2D vertices* |
| [`Decompose()` splits off internal voids](#decompose) | voids stay with their parent | all | silent | `Decompose(`, `decompose(` |
| [Empty input gives an error](#empty-input) | empty result, no error | all | silent | `InvalidConstruction`, `INVALID_CONSTRUCTION`, `NonFiniteVertex`, `NON_FINITE_VERTEX` |
| [Python `Mesh.run_transform` is (n, 4, 3)](#python) | it is (n, 3, 4) | Python | silent | `run_transform` |
| [JS `new Mesh({tolerance})`](#tolerance) | `merge(t)` or `simplify(t)` | JS | silent | `tolerance:`, `.tolerance` |
| [Error message text](#errors) | new text | C++, Python, JS | silent | `ToString(`, `str(Error`, `.status()`, `.message` |
| [ManifoldCAD `setMaterial` reads `NORMAL` from its place in the list](#manifoldcad) | `NORMAL` is always channels 3 to 5 | ManifoldCAD | silent | `setMaterial(` |
| [ManifoldCAD `importManifold` tolerance is in mesh units](#manifoldcad) | it is in world units | ManifoldCAD | silent | `importManifold(` |
| [ManifoldCAD `cleanup()` misses objects made with `new`](#manifoldcad) | it deletes every object the module made | ManifoldCAD | silent | `cleanup(` |
| [C `manifold_as_original(mem, m)`](#c-api) | `manifold_as_original(m, -1)` | C | silent | `manifold_as_original(` |
| [C circular factories with a segment count](#c-api) | pass a `ManifoldCircularQuality*` or NULL | C | loud | `manifold_sphere(`, `manifold_cylinder(`, `manifold_revolve(`, `manifold_cross_section_circle(`, `manifold_cross_section_offset(` |
| [CMake `MANIFOLD_CROSS_SECTION`](#build) | CrossSection is always there | C++ | silent | `MANIFOLD_CROSS_SECTION`, `CLIPPER2` |
| [pkg-config adds `-std=c++17`](#build) | set C++17 or later yourself | C++ | loud | `pkg-config`, `manifold.pc` |
| [`Quality::SetCircularSegments(n)` and other globals](#circular-quality) | pass a `CircularQuality` to each call | all | loud | `Quality::`, `DEFAULT_SEGMENTS`, `DEFAULT_ANGLE`, `DEFAULT_LENGTH`, `circular_segments`, `CircularSegments`, `min_circular_`, `MinCircular`, `CircularDefaults`, `circular_defaults` |
| [`Sphere(r, 32)`](#circular-quality) | `Sphere(r, {32})` | C++ | loud | *the compiler finds these* |
| [`FillRule`](#crosssection) | `CrossSection::EvenOdd`, `CrossSection::NonZero` | C++, C, Python | loud | `FillRule`, `fillrule`, `FILL_RULE` |
| [`Compose`](#compose-and-cleanuptriangles) | `BatchBoolean(parts, OpType::Add)`, JS `union(parts)` | all | loud | `::Compose(`, `.compose(`, `_compose(` |
| [`SetTolerance`, `GetTolerance`, `MeshGL::tolerance`](#tolerance) | `Simplify(t)` or `WithPrecision(p)` | all | loud | `SetTolerance`, `GetTolerance`, `set_tolerance`, `get_tolerance`, `setTolerance`, `meshgl_tolerance`, `meshgl64_tolerance`, `.tolerance`, `tolerance=` |
| [`Smooth`, `SmoothOut`](#smoothing) | `CalculateNormals(a).SmoothByNormals()` | all | loud | `Smooth(`, `smooth(`, `smooth64`, `SmoothOut`, `smooth_out`, `smoothOut` |
| [`minSmoothness` above 0, per-edge `Smoothness`](#smoothing) | write `halfedgeTangent` yourself | all | loud | `Smoothness`, `minSmoothness`, `min_smoothness` |
| [`normalIdx` arguments](#normals) | normals always in channels 3 to 5 | C++, C, Python | loud | `normalIdx`, `normal_idx`, `_w_normals`, `to_mesh(`, `to_mesh64(`, `smooth_by_normals(` |
| [`ExecutionParams::cleanupTriangles`](#compose-and-cleanuptriangles) | delete it | C++ | loud | `cleanupTriangles` |
| [Python and JS return errored Manifolds](#errors) | they raise `ManifoldError` | Python, JS | loud | `.status()` |
| [Python short and camelCase keywords](#python) | snake_case keywords | Python | loud | *the search in [Python](#python)* |
| [Python `level_set` sorts its bounds](#python) | minimum corner first | Python | loud | `level_set(` |
| [JS `Manifold.ofMesh`, `CrossSection.ofPolygons`](#js) | `new Manifold`, `new CrossSection` | JS | loud | `ofMesh`, `ofPolygons` |
| [ManifoldCAD exports an empty model after an error](#manifoldcad) | the error stops the model | ManifoldCAD | loud | *the model or CLI fails* |
| [`manifold-3d/manifoldCAD`](#manifoldcad) | `manifold-cad/manifoldCAD` | ManifoldCAD | loud | `manifold-3d/manifoldCAD`, `manifold-3d/manifold-gltf`, `manifold-3d/lib` |
| [C zeroed `ManifoldMeshGLOptions`](#c-api) | `manifold_meshgl_options_init()` | C | loud | `ManifoldMeshGLOptions`, `ManifoldMeshGL64Options` |
| [C caller-allocated memory](#c-api) | the library allocates | C | loud | `manifold_alloc_`, `_size()`, `manifold_destruct_` |

### Normals

`CalculateNormals(0)`, the usual 3.x call, still builds but now gives flat-shaded normals. `CalculateNormals` and `SmoothByNormals` lost their `normalIdx` argument, so the 0 is now `minSharpAngle` and every edge counts as sharp. Normals always go in property channels 3 to 5, right after the position. This keeps them in one known place, so transforms can update them.

**C++**

```cpp
// 3.x
Manifold n = m.CalculateNormals(0);
Manifold s = m.CalculateNormals(0, 30).SmoothByNormals(0);
MeshGL out = n.GetMeshGL(0);
// 4.0
Manifold n = m.CalculateNormals();
Manifold s = m.CalculateNormals(30).SmoothByNormals();
MeshGL out = n.GetMeshGL();
```

**Python**

```python
# 3.x
n = m.calculate_normals(0)
s = m.calculate_normals(0, 30).smooth_by_normals(0)
out = n.to_mesh(0)
# 4.0
n = m.calculate_normals()
s = m.calculate_normals(30).smooth_by_normals()
out = n.to_mesh()
```

**JS**

```js
// 3.x
const n = m.calculateNormals(0);
const s = m.calculateNormals(0, 30).smoothByNormals(0);
const out = n.getMesh(0);
// 4.0
const n = m.calculateNormals();
const s = m.calculateNormals(30).smoothByNormals();
const out = n.getMesh();
```

JS ignores extra arguments, so `calculateNormals(0, 30)` silently drops the 30, and `getMesh(idx)` and `smoothByNormals(idx)` silently drop the index.

Also:

- If you used a `normalIdx` other than 0, read the normals from channels 3 to 5.
- Normals you write yourself with `SetProperties`, or import in a MeshGL, are now plain properties, so transforms don't rotate them. In 3.x, `GetMeshGL(normalIdx)` rotated them. Only normals from `CalculateNormals`, or from a MeshGL run whose `runFlags` entry has the value 2 bit set, follow transforms.

### Ray hits

`RayHit::faceID` used to be an internal triangle index. It is now the `faceID` of the input MeshGL face the ray hit, so a hit maps back to your own mesh. It is 0 if that input had no `faceID`. The new `originalID` says which input it came from. There is no way to get the internal triangle index. To find what a ray hit, set `faceID` on your input meshes and call `AsOriginal()` on them.

**C++**

```cpp
// 3.x
uint64_t triangle = m.RayCast({0, 0, -5}, {0, 0, 5})[0].faceID;
// 4.0
RayHit hit = m.RayCast({0, 0, -5}, {0, 0, 5})[0];
uint32_t face = hit.faceID;  // the input mesh's faceID
uint32_t input = hit.originalID;  // which input it came from
```

Python and C name the fields `face_id` and `original_id`. JS uses `faceID` and `originalID`, and `faceID` is now a number, not a BigInt.

### Original IDs and face IDs

In 3.x every shape and every imported MeshGL got its own `OriginalID()`. In 4.0 they all get 0, which means "not tracked", unless you call `AsOriginal()`. Tracking is opt-in, so Booleans can merge coplanar faces of untracked inputs.

Runs from untracked inputs merge into one run with `runOriginalID` 0, and coplanar faces across them merge into fewer triangles.

**C++**

```cpp
// 3.x
Manifold part = Manifold::Cube() + Manifold::Cube().Translate({1, 0, 0});
std::vector<uint32_t> ids = part.GetMeshGL().runOriginalID;
// 4.0
Manifold part = Manifold::Cube().AsOriginal() +
                Manifold::Cube().Translate({1, 0, 0}).AsOriginal();
std::vector<uint32_t> ids = part.GetMeshGL().runOriginalID;
```

**Python**

```python
# 3.x
part = Manifold.cube() + Manifold.cube().translate((1, 0, 0))
ids = part.to_mesh().run_original_id
# 4.0
part = Manifold.cube().as_original() + Manifold.cube().translate((1, 0, 0)).as_original()
ids = part.to_mesh().run_original_id
```

**JS**

```js
// 3.x
const part = Manifold.cube().add(Manifold.cube().translate([1, 0, 0]));
const ids = part.getMesh().runOriginalID;
// 4.0
const part = Manifold.cube().asOriginal().add(
    Manifold.cube().translate([1, 0, 0]).asOriginal());
const ids = part.getMesh().runOriginalID;
```

Output `MeshGL::faceID` changed the same way. In 3.x it always had one entry per triangle, and 3.x filled in coplanar-face IDs where the input had none. In 4.0 it is empty unless an input set `faceID`, and triangles from inputs without one get 0. If you read `faceID` from output, set `faceID` on your input meshes.

### Precision

In 3.x Booleans treated points within 1e-12 of the largest coordinate as equal. In 4.0 each Manifold carries its own relative precision, so that the precision follows the data:

- MeshGL input and built shapes, such as `Cube`, `Sphere`, `Extrude` and `LevelSet`, get float precision, about 1.2e-7.
- MeshGL64 input gets 1e-12.
- A Boolean uses the finest precision among its inputs.

So faces that are coplanar within float precision now merge, and Boolean results can have fewer triangles. MeshGL doesn't store precision, so a Manifold rebuilt from `GetMeshGL()` output gets float precision again.

To get 3.x's 1e-12, build from MeshGL64 (`Mesh64` in Python and JS), or set the precision on one input of each Boolean. This doesn't exactly reproduce 3.x, which also had a separate tolerance.

**C++**

```cpp
// 4.0
Manifold r = a.WithPrecision(kMinRelativePrecision) + b;
```

**Python**

```python
# 4.0
r = a.with_precision(MIN_RELATIVE_PRECISION) + b
```

**JS**

```js
// 4.0
const r = a.withPrecision(MIN_RELATIVE_PRECISION).add(b);
```

### Tolerance

`SetTolerance`, `GetTolerance` and `MeshGL::tolerance` are gone. Two calls replace them, one for each job the tolerance did:

- To remove detail smaller than `t` now, use `Simplify(t)`.
- To make later operations treat points within `t` as equal, use `WithPrecision(t / scale)`, where `scale` is the largest absolute coordinate of the bounding box. Precision is relative, not absolute.

A Boolean uses the finest precision among its inputs, so set the precision on every input. `GetPrecision()` replaces `GetTolerance()` (`tolerance()` in JS) and returns the relative value.

**C++**

```cpp
// 3.x
Manifold r = m.SetTolerance(0.01);
// 4.0
Manifold r = m.Simplify(0.01);  // remove detail now
Manifold p = m.WithPrecision(0.01 / m.BoundingBox().Scale());  // merge later
```

**Python**

```python
# 3.x
r = m.set_tolerance(0.01)
# 4.0
r = m.simplify(0.01)  # remove detail now
p = m.with_precision(0.01 / max(abs(v) for v in m.bounding_box()))  # merge later
```

**JS**

```js
// 3.x
const r = m.setTolerance(0.01);
// 4.0
const r = m.simplify(0.01);  // remove detail now
const {min, max} = m.boundingBox();
const p = m.withPrecision(0.01 / Math.max(...min.map(Math.abs), ...max.map(Math.abs)));  // merge later
```

If you set `MeshGL::tolerance` to merge vertices, pass the value to `Merge(t)`. If you set it to simplify, call `Simplify(t)` on the result. Python's `Mesh(..., tolerance=)` raises a TypeError. JS ignores a `tolerance` option on `new Mesh`, and `mesh.tolerance` is undefined.

### Circular quality

The global settings in `Quality` and the constants `DEFAULT_SEGMENTS`, `DEFAULT_ANGLE` and `DEFAULT_LENGTH` are gone. Pass a `CircularQuality` to each call that makes a round shape instead, so that settings don't leak between callers and threads. Its fields start at the old defaults.

If you delete the global calls without passing a quality, your code still runs and your round shapes come out at the default resolution.

C++ no longer takes a bare int for a segment count. Write `{32}` for 32 segments and `{}` for the default. Python and JS still take an int.

**C++**

```cpp
// 3.x
Quality::SetCircularSegments(64);
Manifold s = Manifold::Sphere(10);
Manifold c = Manifold::Cylinder(5, 1, -1, 32);
// 4.0
CircularQuality fine;
fine.segments = 64;
Manifold s = Manifold::Sphere(10, fine);
Manifold c = Manifold::Cylinder(5, 1, -1, {32});
```

**Python**

```python
# 3.x
set_circular_segments(64)
s = Manifold.sphere(10)
c = Manifold.cylinder(5, 1, circular_segments=32)
# 4.0
s = Manifold.sphere(10, quality=64)
c = Manifold.cylinder(5, 1, quality=32)
```

**JS**

```js
// 3.x
setCircularSegments(64);
const s = Manifold.sphere(10);
// 4.0
const s = Manifold.sphere(10, 64);
```

`SetMinCircularAngle(a)` and `SetMinCircularEdgeLength(l)` become the `minAngle` and `minEdgeLength` fields (`min_angle` and `min_edge_length` in Python). `GetCircularSegments(r)` becomes `quality.SegmentsFor(r)`, and `segmentsFor(r, quality)` in JS. `ResetToDefaults()` has no replacement, since there is no global state.

For a sphere, 3.x rounded the global count down to a multiple of 4, and 4.0 rounds a per-call count up. So `SetCircularSegments(30)` gave 28 segments, and `{30}` gives 32.

A segment count on a partial `Revolve` now counts segments per full circle, so the part matches the same part of a full revolve. A 90 degree revolve gets a quarter of the count, rounded up. So `Revolve(polys, 30, 90)` made 30 divisions in 3.x, and `Revolve(polys, {30}, 90)` makes 8. To keep an exact division count, use `ForDivisions`.

**C++**

```cpp
// 3.x
Manifold r = Manifold::Revolve(polys, 30, 90);
// 4.0
Manifold r = Manifold::Revolve(polys, CircularQuality::ForDivisions(30, 90), 90);
```

**Python**

```python
# 3.x
r = Manifold.revolve(cs, 30, 90)
# 4.0
r = Manifold.revolve(cs, CircularQuality.for_divisions(30, 90), 90)
```

**JS**

```js
// 3.x
const r = Manifold.revolve(polys, 30, 90);
// 4.0
const r = Manifold.revolve(polys, forDivisions(30, 90), 90);
```

### MeshGL Merge

`MeshGL::Merge()` is now const, so it works on a mesh you can't change. It used to change the mesh and return whether it found anything to merge. It now returns a merged copy, takes an optional tolerance, and leaves the mesh alone. In C++ a bare `mesh.Merge();` only warns, and in Python and JS it does nothing.

**C++**

```cpp
// 3.x
mesh.Merge();
// 4.0
mesh = mesh.Merge();
```

**Python**

```python
# 3.x
mesh.merge()
# 4.0
mesh = mesh.merge()
```

**JS**

```js
// 3.x
mesh.merge();
// 4.0
mesh = mesh.merge();
```

In Python and JS, `if mesh.merge():` is now always true. To find out whether it merged anything, compare the length of `mergeFromVert` on the result with its length on the input.

### Degenerate triangles on import

`Manifold(mesh)` used to clean up degenerate triangles, such as zero-area slivers. It now keeps them, so the Manifold matches your mesh. It still drops triangles that have a repeated vertex after merging. To clean the mesh as 3.x did, call `RemoveDegenerates()`.

**C++**

```cpp
// 4.0
Manifold clean = Manifold(mesh).RemoveDegenerates();
```

**Python**

```python
# 4.0
clean = Manifold(mesh).remove_degenerates()
```

**JS**

```js
// 4.0
const clean = new Manifold(mesh).removeDegenerates();
```

### CrossSection

Read this section if you call `Simplify()`, pass a fill rule, or compare 2D output. CrossSection now runs on Manifold's own 2D engine instead of Clipper2. Results cover the same area, but vertex order and vertex counts can differ. If your tests compare 2D output vertex by vertex, compare areas or shapes instead.

`Simplify()` with no argument used to remove detail up to 1e-6. Its default now scales with the coordinates, so at ordinary sizes it removes far less. To get the 3.x default, pass 1e-6.

**C++**

```cpp
// 3.x
CrossSection s = cs.Simplify();
// 4.0
CrossSection s = cs.Simplify(1e-6);
```

**Python**

```python
# 3.x
s = cs.simplify()
# 4.0
s = cs.simplify(1e-6)
```

**JS**

```js
// 3.x
const s = cs.simplify();
// 4.0
const s = cs.simplify(1e-6);
```

The `FillRule` argument is gone, because the 4.0 constructor uses the positive fill rule only, which we think is the right default. Named constructors replace `EvenOdd` and `NonZero`, and `Positive` is the plain constructor. There is no `Negative` constructor. Reverse every contour and use the plain constructor instead, which gives the same area.

**C++**

```cpp
// 3.x
CrossSection e(polys, CrossSection::FillRule::EvenOdd);
CrossSection z(polys, CrossSection::FillRule::NonZero);
CrossSection p(polys, CrossSection::FillRule::Positive);
CrossSection n(polys, CrossSection::FillRule::Negative);
// 4.0
CrossSection e = CrossSection::EvenOdd(polys);
CrossSection z = CrossSection::NonZero(polys);
CrossSection p(polys);
Polygons reversed = polys;
for (SimplePolygon& c : reversed) std::reverse(c.begin(), c.end());
CrossSection n(reversed);
```

**Python**

```python
# 3.x
e = CrossSection(polys, FillRule.EvenOdd)
z = CrossSection(polys, fillrule=FillRule.NonZero)
n = CrossSection(polys, FillRule.Negative)
# 4.0
e = CrossSection.even_odd(polys)
z = CrossSection.non_zero(polys)
n = CrossSection([c[::-1] for c in polys])
```

**JS**

```js
// 3.x
const e = new CrossSection(polys, 'EvenOdd');
const z = CrossSection.ofPolygons(polys, 'NonZero');
const n = new CrossSection(polys, 'Negative');
// 4.0
const e = CrossSection.evenOdd(polys);
const z = CrossSection.nonZero(polys);
const n = new CrossSection(polys.map(c => [...c].reverse()));
```

JS ignores the extra argument, so `new CrossSection(polys, 'EvenOdd')` still runs, with or without `new`, and silently uses the positive rule.

### Decompose

A solid with an internal void used to decompose into the outer solid plus a separate piece for the void. To match `CrossSection::Decompose`, the void now stays with its parent. So code that counts pieces gets fewer.

### Empty input

Empty input now gives an empty result with no error, so a profile that shrinks to nothing gives an empty part. This covers `Extrude` and `Revolve` of an empty profile, or of one whose contours are all too small. It also covers `Revolve` of contours that all lie at negative X. It also covers `TrimByPlane` of an empty Manifold and `LevelSet` over an empty box. In 3.x these gave `InvalidConstruction` or `NonFiniteVertex`. If you used that error to detect empty input, check for an empty result instead.

**C++**

```cpp
// 3.x
bool empty = Manifold::Extrude(polys, 5).Status() == Manifold::Error::InvalidConstruction;
// 4.0
bool empty = Manifold::Extrude(polys, 5).IsEmpty();
```

**Python**

```python
# 3.x
empty = Manifold.extrude(cs, 5).status() == Error.InvalidConstruction
# 4.0
empty = Manifold.extrude(cs, 5).is_empty()
```

**JS**

```js
// 3.x
const empty = Manifold.extrude(polys, 5).status() === 'InvalidConstruction';
// 4.0
const empty = Manifold.extrude(polys, 5).isEmpty();
```

### Smoothing

`Manifold::Smooth(mesh)`, `SmoothOut` and the `Smoothness` type are gone, since `CalculateNormals` followed by `SmoothByNormals` covers the same use. Results can differ where sharp edges meet. For example, `SmoothOut(60)` rounded a cube's corners, and the new calls keep it a cube. There is no replacement for `minSmoothness` above 0 or for per-edge sharpness. For those, write `halfedgeTangent` in your MeshGL yourself, as `samples/src/scallop.cpp` does.

**C++**

```cpp
// 3.x
Manifold a = Manifold::Smooth(mesh).Refine(8);
Manifold b = m.SmoothOut(60).Refine(8);
// 4.0
Manifold a = Manifold(mesh).CalculateNormals(180).SmoothByNormals().Refine(8);
Manifold b = m.CalculateNormals(60).SmoothByNormals().Refine(8);
```

**Python**

```python
# 3.x
a = Manifold.smooth(mesh).refine(8)
b = m.smooth_out(60).refine(8)
# 4.0
a = Manifold(mesh).calculate_normals(180).smooth_by_normals().refine(8)
b = m.calculate_normals(60).smooth_by_normals().refine(8)
```

**JS**

```js
// 3.x
const a = Manifold.smooth(mesh).refine(8);
const b = m.smoothOut(60).refine(8);
// 4.0
const a = new Manifold(mesh).calculateNormals(180).smoothByNormals().refine(8);
const b = m.calculateNormals(60).smoothByNormals().refine(8);
```

`ExecutionContext::Smooth` is gone too. Use `FromMeshGL`, then the same calls.

### Compose and cleanupTriangles

`Manifold::Compose` and `CrossSection::Compose` are gone. Use `BatchBoolean` with `OpType::Add`, which gives a valid result even when the parts overlap. `ExecutionParams::cleanupTriangles` had no effect, so delete it.

**C++**

```cpp
// 3.x
Manifold whole = Manifold::Compose(parts);
CrossSection flat = CrossSection::Compose(sections);
// 4.0
Manifold whole = Manifold::BatchBoolean(parts, OpType::Add);
CrossSection flat = CrossSection::BatchBoolean(sections, OpType::Add);
```

**Python**

```python
# 3.x
whole = Manifold.compose(parts)
flat = CrossSection.compose(sections)
# 4.0
whole = Manifold.batch_boolean(parts, OpType.Add)
flat = CrossSection.batch_boolean(sections, OpType.Add)
```

**JS**

```js
// 3.x
const whole = Manifold.compose(parts);
const flat = CrossSection.compose(sections);
// 4.0
const whole = Manifold.union(parts);
const flat = CrossSection.union(sections);
```

### Errors

Read this section if you check error statuses or messages, or use Python or JS.

Error messages now use the same text in every language. Match the error code, not the text. In Python, `str(Error.NotManifold)` was `"Error.NotManifold"` and is now `"Not manifold"`, so use `.name`. In JS, match `e.code`, not `e.message`. In C++, `ToString(status)` is now in every build, not only debug builds, and returns `const char*`.

Python and JS now raise or throw `ManifoldError` instead of returning a Manifold with an error status, so an error can't pass unnoticed. In 3.x, JS threw only from the `Manifold` constructor, `warp` and `warpBatch`. In 4.0, Booleans, transforms, `TrimByPlane`, `WithContext`, `Status` and CrossSection methods other than extrude and revolve don't throw. Other calls that return a Manifold check their result, and queries such as `IsEmpty` and `Volume` check their input. So `(a ^ b).is_empty()` on an errored result now raises instead of reading as "no overlap". A cancel raises `ManifoldCancelled` in Python and sets `code` to `'Cancelled'` in JS.

**Python**

```python
# 3.x
m = Manifold(mesh)
if m.status() != Error.NoError:
    print(m.status())
# 4.0
try:
    m = Manifold(mesh)
except ManifoldError as e:
    print(e.code)
```

**JS**

```js
// 3.x
const r = m.refine(4);
if (r.status() !== 'NoError') console.log(r.status());
// 4.0
let r;
try {
  r = m.refine(4);
} catch (e) {
  if (!(e instanceof ManifoldError)) throw e;
  console.log(e.code);
}
```

### Python

These changes affect only Python. Keyword arguments now use snake_case and say what they mean. Positional calls are unaffected. The old keywords raise a TypeError.

| Call | 3.x keyword | 4.0 keyword |
| --- | --- | --- |
| `Manifold.translate` | `t` | `v` |
| `Manifold.rotate` | `v` | `degrees` |
| `Manifold.mirror` | `v` | `normal` |
| `CrossSection.mirror` | `ax` | `normal` |
| `CrossSection.scale` | `scale` | `v` |
| `Manifold.extrude`, `Manifold.revolve` | `crossSection` | `cross_section` |
| `Manifold.level_set`, `ExecutionContext.level_set` | `f`, `edgeLength` | `sdf`, `edge_length` |
| `Manifold.set_properties` | `new_num_prop`, `f` | `num_prop`, `prop_func` |
| `Manifold.hull_points`, `CrossSection.hull_points` | `pts` | `points` |
| `cylinder`, `sphere`, `revolve`, `circle`, `offset` | `circular_segments` | `quality` |
| `CrossSection.simplify` | `epsilon` | `tolerance` |

This search finds the old keywords. Some are also 4.0 keywords, such as `v`, so check each hit against the table.

```sh
git grep -nE '\b(t|v|ax|scale|crossSection|f|edgeLength|new_num_prop|pts|epsilon|circular_segments)=' -- '*.py'
```

`Mesh.run_transform` is now (n, 3, 4), the shape `Manifold.transform` takes, instead of (n, 4, 3). Indexing it the old way reads the wrong values without an error. Passing an (n, 4, 3) array to `Mesh(run_transform=...)` raises a TypeError, so convert it with `np.swapaxes(old, 1, 2)`.

```python
# 3.x
part = m.transform(mesh.run_transform[0].T)
# 4.0
part = m.transform(mesh.run_transform[0])
```

`Manifold.project()` no longer simplifies its result, to match the other languages. The result has the same area but can have more vertices. For the 3.x result, simplify it yourself.

```python
# 3.x
outline = m.project()
# 4.0
outline = m.project().simplify(1e-6)
```

`level_set` no longer sorts its bounds, to match C++, which rejects inverted bounds. Pass the minimum corner first, then the maximum corner.

### JS

`Manifold.ofMesh` and `CrossSection.ofPolygons` are gone. Use the constructors, which do the same thing.

```js
// 3.x
const a = Manifold.ofMesh(mesh);
const c = CrossSection.ofPolygons(polys);
// 4.0
const a = new Manifold(mesh);
const c = new CrossSection(polys);
```


### ManifoldCAD

Read this section if you import ManifoldCAD, use its circular-quality globals, set materials, import models or embed it.

ManifoldCAD moved to its own npm package, `manifold-cad`, so `manifold-3d` no longer pulls in its dependencies. Models that run in the ManifoldCAD editor or CLI still resolve the old import path. Code that imports ManifoldCAD directly must change:

- `manifold-3d/manifoldCAD` becomes `manifold-cad/manifoldCAD`.
- `manifold-3d/manifold-gltf` and `manifold-3d/lib/...` become `manifold-cad/manifold-gltf` and `manifold-cad/lib/...`.
- The `manifold-cad` command now comes from the `manifold-cad` package, so install that package to run it.

In models:

- The globals `setCircularSegments`, `setMinCircularAngle`, `setMinCircularEdgeLength` and `resetToCircularDefaults` are gone. So are the `getCircularSegments`, `getMinCircularAngle` and `getMinCircularEdgeLength` imports. Pass a quality to each call, such as `Manifold.sphere(10, {minAngle: 2})`.
- An error stops the model, and the CLI exits with code 1. In 3.x it exported an empty model. Catch `ManifoldError` where you expect one.
- In `setMaterial(m, {attributes})`, `NORMAL` always reads channels 3 to 5, wherever it is in the list, and the other attributes follow it. So `['TEXCOORD_0', 'NORMAL']` used to mean UV in 3 and 4 and normal in 5 to 7. It now means normal in 3 to 5 and UV in 6 and 7.
- `importManifold(src, {tolerance})` used to measure the tolerance in the mesh's own units. It now uses world units.

If you embed ManifoldCAD, `cleanup()` now deletes every Manifold and CrossSection the module made. That includes ones you made with `new` and results of calls such as `minkowskiSum` and `withContext`. Don't use one after `cleanup()`.

### Build

4.0 always builds CrossSection and no longer depends on Clipper2. The CMake options `MANIFOLD_CROSS_SECTION`, `MANIFOLD_CROSS_SECTION_BACKEND` and `MANIFOLD_USE_BUILTIN_CLIPPER2` are gone. The installed `manifoldConfig.cmake` no longer sets `MANIFOLD_CROSS_SECTION`, so a downstream `if(MANIFOLD_CROSS_SECTION)` is now false. The pkg-config file no longer adds `-std=c++17`, so set C++17 or later yourself.

### C API

The C API follows the C++ changes above, with C names. It also changes how memory works, so that callers don't need to know object sizes. Functions no longer take a caller-allocated `void* mem` first argument. Every function that returns `T*` allocates the result, and you free it with `manifold_delete_<type>`. The MeshGL and triangulation array getters return `const` pointers into their argument, which stay valid only while it lives.

```c
/* 3.x */
ManifoldManifold* c = manifold_cube(manifold_alloc_manifold(), 1, 1, 1, 0);
ManifoldMeshGL* mesh = manifold_get_meshgl(manifold_alloc_meshgl(), c);
float* props = malloc(manifold_meshgl_vert_properties_length(mesh) * sizeof(float));
manifold_meshgl_vert_properties(props, mesh);
free(props);
manifold_delete_meshgl(mesh);
manifold_delete_manifold(c);
/* 4.0 */
ManifoldManifold* c = manifold_cube(1, 1, 1, 0);
ManifoldMeshGL* mesh = manifold_get_meshgl(c);
const float* props = manifold_meshgl_vert_properties(mesh); /* valid while mesh lives */
manifold_delete_meshgl(mesh);
manifold_delete_manifold(c);
```

Other changes:

- `manifold_alloc_*`, `manifold_*_size` and `manifold_destruct_*` are gone.
- `manifold_split` and `manifold_split_by_plane` return two separate objects, so delete both. `manifold_manifold_vec_get`, `manifold_cross_section_vec_get` and `manifold_polygons_get_simple` return copies, so delete those too.
- The MeshGL options structs start with `struct_size`, and passing a zeroed struct aborts at run time. Start from `manifold_meshgl_options_init()` or `manifold_meshgl64_options_init()`, or set `struct_size` yourself in a binding that doesn't compile the header.
- In `ManifoldRayHit`, `face_id` is now 32 bits, and `original_id` and `crossing` are new. Update bindings that declare it by hand.
- Circular factories take a `const ManifoldCircularQuality*`, or NULL for the defaults.
- The CrossSection constructors lost their fill rule. Use `manifold_cross_section_even_odd_polygons` and `_non_zero_polygons`, and their `_simple_polygon` forms.
- `manifold_compose` and `manifold_cross_section_compose` become `manifold_batch_boolean` and `manifold_cross_section_batch_boolean` with `MANIFOLD_ADD`.
- `manifold_cross_section_warp_context` becomes `manifold_cross_section_warp`.
- `MANIFOLD_VERTEX_INDEX_OUT_OF_BOUNDS` becomes `MANIFOLD_VERTEX_OUT_OF_BOUNDS`.
- `manifold_get_meshgl_w_normals` and `manifold_get_meshgl64_w_normals` are gone. Use `manifold_get_meshgl` and `manifold_get_meshgl64`.
- The unused types `ManifoldIVec3`, `ManifoldVec4` and `ManifoldProperties` are gone.
- `manifold_remove_degenerates` cleans an imported mesh, as `RemoveDegenerates` does.
- `manifold_cross_section_simplify(cs, 0)` now uses a tolerance from the section's coordinates, not 0.

**`manifold_as_original(mem, m)` keeps its old arity, but its second argument is now an `int` ID. Compilers older than GCC 14 or Clang 15 may only warn and pass the pointer as the ID. Change it to `manifold_as_original(m, -1)`. `manifold_meshgl_merge(mem, m)` and `manifold_meshgl64_merge(mem, m)` also keep two arguments, but compilers reject them, so change them to `manifold_meshgl_merge(m, 0)`. If you drop `mem` from a circular factory and keep the segment count, as in `manifold_sphere(r, 32)`, the count becomes the quality pointer. That call also builds with only a warning, then crashes. Pass a `ManifoldCircularQuality*` or NULL instead. Build with `-Werror=int-conversion` to catch any you miss.**

### For automated upgrades

Follow these steps in order.

1. **Record a baseline on 3.x.** For each test model, save the volume, surface area, triangle count, genus and `Decompose` piece count. Also save any `OriginalID`, `faceID` or `RayHit` values your code reads. Check: every model has one saved record.
2. **Find the silent changes while still on 3.x.** For each silent row of the checklist, search for every entry in its "Search for" column as a fixed string, for example `git grep -nF -e 'CalculateNormals(' -e 'calculate_normals(' -e 'calculateNormals('`. Read the row's section, then note the 4.0 code for each hit, or why the change doesn't apply. Check: every hit has a note.
3. **Upgrade and build.** Build C with `-Werror=int-conversion`. Fix each build or import error with the loud rows. Python and JS report some loud changes only when the call runs, so also search for each loud row's entries, and run the keyword search in [Python](#python). Check: the code builds, or imports and starts, and every loud hit is changed.
4. **Apply the notes from step 2.** Check: run the step 2 searches again. Every hit is either changed or noted as not applying. Many 4.0 calls keep their old names, so expect hits.
5. **Review new errors.** In Python and JS, each new `ManifoldError` comes from a call that used to return an errored Manifold, or from input that 4.0 now rejects. Fix the input or catch the error. Check: the tests pass.
6. **Compare with the baseline.** Check: a checklist row or the 4.0 release notes explain every difference beyond rounding. Report the rest as bugs.
