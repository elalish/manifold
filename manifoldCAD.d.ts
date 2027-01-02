/**
 * {@include ../../README.md#IncludeInUserGuide}
 *
 * {@include ../../documents/using-manifoldcad.md}
 *
 * {@include ../../documents/tips.md}
 *
 * @packageDocumentation
 * @module manifoldCAD
 */

import type * as GLTFTransform from '@gltf-transform/core';

/**
 * @hidden
 * @inline
 */
export declare type AnimationMode = 'loop' | 'ping-pong';

/**
 * The abstract class from which other classes inherit.  Common methods and
 * properties live here.
 * @group Scene Graph
 */
export declare abstract class BaseGLTFNode {
    #private;
    name?: string;
    translation?: Vec3 | ((t: number) => Vec3);
    /**
     * From the reference frame of the model being rotated, rotations are applied
     * in *z-y'-x"* order. That is yaw first, then pitch and finally roll.
     *
     * From the global reference frame, a model will be rotated in *x-y-z* order.
     * That is about the global X axis, then global Y axis, and finally global Z.
     *
     * This matches the behaviour of `Manifold.rotate()`.
     */
    rotation?: Vec3 | ((t: number) => Vec3);
    scale?: Vec3 | ((t: number) => Vec3);
    /**
     * Operations added by `translate()` and `rotate()`, in order.
     * Replaced rather than changed, so clones never share additions.
     * @internal
     */
    transforms: ReadonlyArray<{
        type: 'translate' | 'rotate';
        value: Vec3 | ((t: number) => Vec3);
    }>;
    /**
     * Move this node, after its `scale`, `rotation`, `translation` and any
     * earlier `translate()` or `rotate()` calls.
     *
     * Pass a function of time to animate the move, as with the `translation`
     * property.  Calls can be chained, and are applied in the order they are
     * made, just like `Manifold.translate()` and `Manifold.rotate()`:
     *
     * ```js
     * // Spin a planet on its axis, place it, then orbit it around the origin.
     * planet.rotate(t => [0, 0, -720 * t])
     *     .translate([20, 0, 0])
     *     .rotate(t => [0, 0, 360 * t]);
     * ```
     *
     * @param translation [X, Y, Z], or a function from time to [X, Y, Z].
     */
    translate(translation: Vec3 | ((t: number) => Vec3)): this;
    /**
     * Rotate this node about the origin of its parent, after its `scale`,
     * `rotation`, `translation` and any earlier `translate()` or `rotate()`
     * calls.  Angles are in degrees, applied like the `rotation` property.
     *
     * Pass a function of time to animate the rotation.  See `translate()`.
     *
     * @param rotation [X, Y, Z] degrees, or a function from time to [X, Y, Z].
     */
    rotate(rotation: Vec3 | ((t: number) => Vec3)): this;
    constructor(parent?: BaseGLTFNode);
    get parent(): BaseGLTFNode | undefined;
    /**
     * Does this node have any geometry that needs to be converted on export?
     * @internal
     */
    isEmpty(): boolean;
}

/**
 * A three dimensional box, aligned to the coordinate system.
 *
 * @see {@link Manifold.boundingBox}
 * @see {@link Manifold.levelSet}
 */
export declare type Box = {
    min: Vec3,
    max: Vec3
};

/**
 * Controls how circular shapes are quantized on construction. A number sets
 * `segments`. Missing fields use their defaults.
 *
 * If segments is greater than two (for a sphere, positive), it takes
 * precedence. Otherwise the minimum is used of the segments calculated based on
 * edge length and angle, rounded up to the nearest multiple of four.
 *
 * - `segments`: Number of segments in a full 360-degree circle, the same as
 *   passing a number. Partial revolves use the matching fraction of it,
 *   rounded up, ignoring an excess of one unit in the last place so
 *   floating-point error cannot add a division. A sphere rounds it up to a
 *   multiple of four. Default is 0, meaning no constraint is applied.
 * - `minAngle`: Minimum angle in degrees between consecutive segments. Default
 *   is 10.
 * - `minEdgeLength`: Minimum length of segments. Default is 1.
 */
export declare type CircularQuality =
number|{segments?: number, minAngle?: number, minEdgeLength?: number};

/**
 * Two-dimensional cross sections guaranteed to be without self-intersections,
 * or overlaps between polygons (from construction onwards). Polygon clipping
 * (boolean) and offsetting use Manifold's own robust floating-point predicates.
 *
 * @see {@link https://manifoldcad.org/docs/html/classmanifold_1_1_cross_section.html | C++ API: CrossSection Class Reference}
 * @group Basics
 */
export declare class CrossSection {
    /**
     * Create a 2d cross-section from a set of contours (complex polygons). A
     * boolean union operation (with the Positive filling rule) is performed to
     * combine overlapping polygons and ensure the resulting CrossSection is free
     * of intersections.
     *
     * @param contours A set of closed paths describing zero or more complex
     * polygons.
     * @group Basics
     */
    constructor(contours: Polygons);

    // Shapes

    /**
     * Constructs a square with the given XY dimensions. By default it is
     * positioned in the first quadrant, touching the origin. If any dimensions in
     * size are negative or non-finite, or if all are zero, an empty CrossSection
     * will be returned.
     *
     * @param size The X, and Y dimensions of the square.
     * @param center Set to true to shift the center to the origin.
     * @group Constructors
     */
    static square(size?: Readonly<Vec2>|number, center?: boolean): CrossSection;

    /**
     * Constructs a circle of a given radius.
     *
     * @param radius Radius of the circle. Must be positive.
     * @param quality Number of segments in a full circle, see
     * {@link CircularQuality}.
     * @group Constructors
     */
    static circle(radius: number, quality?: CircularQuality): CrossSection;

    // Extrusions (2d to 3d manifold)

    /**
     * Constructs a manifold by extruding the cross-section along Z-axis. Throws a
     * ManifoldError with code 'InvalidConstruction' for an invalid parameter or a
     * non-finite vertex. An empty cross-section gives an empty Manifold with no
     * error.
     *
     * @param height Z-extent of extrusion.
     * @param nDivisions Number of extra copies of the crossSection to insert into
     * the shape vertically; especially useful in combination with twistDegrees to
     * avoid interpolation artifacts. Default is none.
     * @param twistDegrees Amount to twist the top crossSection relative to the
     * bottom, interpolated linearly for the divisions in between.
     * @param scaleTop Amount to scale the top (independently in X and Y). A
     * single number scales X and Y equally. If the scale is {0, 0}, a pure cone
     * is formed with only a single vertex at the top. Default {1, 1}.
     * @param center If true, the extrusion is centered on the z-axis through the
     *     origin
     * as opposed to resting on the XY plane as is default.
     * @group Transformations
     */
    extrude(
    height: number, nDivisions?: number, twistDegrees?: number,
    scaleTop?: Readonly<Vec2>|number, center?: boolean): Manifold;

    /**
     * Constructs a manifold by revolving this cross-section around its Y-axis and
     * then setting this as the Z-axis of the resulting manifold. If the contours
     * cross the Y-axis, only the part on the positive X side is used.
     * Geometrically valid input will result in geometrically valid output.
     * Throws a ManifoldError with code 'InvalidConstruction' for an invalid angle
     * or a non-finite vertex. An empty cross-section gives an empty Manifold with
     * no error.
     *
     * @param quality Number of segments in a full circle, see
     * {@link CircularQuality}. A partial revolve uses the matching fraction of
     * it, rounded up, ignoring an excess of one unit in the last place. For an
     * exact number of divisions, use {@link forDivisions}.
     * @param revolveDegrees Number of degrees to revolve. Must be finite and
     * nonzero. A negative value revolves the other way. Default is 360 degrees.
     * @group Transformations
     */
    revolve(quality?: CircularQuality, revolveDegrees?: number): Manifold;

    /**
     * The space that this cross-section passes through while it moves along a
     * path. Throws a ManifoldError with code 'InvalidConstruction' if a pose or a
     * vertex is not finite.
     *
     * Between two poses each vert moves in a straight line, so use enough of them
     * for turns.
     *
     * @param path The poses in order, of which the Z-axis is not used. For a
     *     closed loop, repeat the first one at the end.
     * @group Transformations
     */
    sweep(path: readonly Readonly<Mat4>[]): Manifold;

    // Transformations

    /**
     * Transform this CrossSection in space. Stored in column-major order. This
     * operation can be chained. Transforms are combined and applied lazily.
     *
     * @param m The affine transformation matrix to apply to all the vertices. The
     *     last row is ignored.
     * @group Transformations
     */
    transform(m: Mat3): CrossSection;

    /**
     * Move this CrossSection in space. This operation can be chained. Transforms
     * are combined and applied lazily.
     *
     * @param v The vector to add to every vertex.
     * @group Transformations
     */
    translate(v: Readonly<Vec2>): CrossSection;
    translate(x: number, y?: number): CrossSection;

    /**
     * Applies a (Z-axis) rotation to the CrossSection, in degrees. This operation
     * can be chained. Transforms are combined and applied lazily.
     *
     * @param degrees degrees about the Z-axis to rotate.
     * @group Transformations
     */
    rotate(degrees: number): CrossSection;

    /**
     * Scale this CrossSection in space. This operation can be chained. Transforms
     * are combined and applied lazily.
     *
     * @param v The vector to multiply every vertex by per component.
     * @group Transformations
     */
    scale(v: Readonly<Vec2>|number): CrossSection;


    /**
     * Mirror this CrossSection over the line with the given normal. A zero
     * vector, or one with a non-finite component, gives an empty CrossSection.
     * This operation can be chained. Transforms are combined and applied lazily.
     *
     * @param normal the normal of the mirror line
     * @group Transformations
     */
    mirror(normal: Readonly<Vec2>): CrossSection;

    /**
     * Move the vertices of this CrossSection (creating a new one) according to
     * any arbitrary input function, followed by a union operation (with a
     * Positive fill rule) that ensures any introduced intersections are not
     * included in the result.
     *
     * @param warpFunc A function that modifies a given vertex position.
     * @group Transformations
     */
    warp(warpFunc: (vert: Vec2) => void): CrossSection;

    /**
     * Batch version of warp(). The callback receives the vertices of all
     * contours, in contour order, as a flat array of xyxy... (length = count *
     * 2) and may modify it in-place. Rethrows any error from warpFunc.
     *
     * @param warpFunc A function that modifies the given vertex positions.
     * @group Transformations
     */
    warpBatch(warpFunc: (verts: Float64Array, count: number) => void):
    CrossSection;

    /**
     * Inflate the contours in CrossSection by the specified delta, handling
     * corners according to the given JoinType.
     *
     * @param delta How far to move the boundary. Positive values grow the
     * shape: outer contours move out and holes shrink. Negative values shrink it.
     * @param joinType How to close the gap at corners where the offset edges pull
     * apart. Defaults to Round.
     * @param miterLimit For Miter joins, how far a miter point may be from its
     * corner vertex, as a multiple of |delta|, before Square is used instead.
     * Values below 2 or not finite are treated as 2, the default.
     * @param quality Number of segments per 360 degrees of
     * <B>JoinType::Round</B> corners (roughly, the number of vertices that
     * will be added to each contour), see {@link CircularQuality}.
     * @group Transformations
     */
    offset(
    delta: number, joinType?: JoinType, miterLimit?: number,
    quality?: CircularQuality): CrossSection;

    /**
     * Removes each vertex that lies within the tolerance of the straight line
     * through its two neighbors, smallest deviation first, and drops contours
     * thin enough to vanish at that tolerance. The result is then cleaned up so
     * it has no overlaps or self-intersections, which can add vertices where
     * contours cross.
     *
     * Offset keeps a copy of every input vertex, even collinear ones, so this is
     * useful after it, especially before offsetting again.
     *
     * @param tolerance minimum distance vertices must diverge from the
     *     hypothetical outline without them in order to be included in the
     *     output. Default 0 uses the cross-section's own tolerance, which is
     *     geometry-scale-derived and may be larger than a fixed epsilon for
     *     large-coordinate geometry. Pass an explicit value to override.
     * @group Transformations
     */
    simplify(tolerance?: number): CrossSection;

    // Clipping Operations

    /**
     * Boolean union
     * @group Boolean
     */
    add(other: CrossSection|Polygons): CrossSection;

    /**
     * Boolean difference
     * @group Boolean
     */
    subtract(other: CrossSection|Polygons): CrossSection;

    /**
     * Boolean intersection
     * @group Boolean
     */
    intersect(other: CrossSection|Polygons): CrossSection;

    /**
     * Boolean union of the cross-sections a and b
     * @group Boolean
     */
    static union(a: CrossSection|Polygons, b: CrossSection|Polygons):
    CrossSection;

    /**
     * Boolean difference of the cross-section b from the cross-section a
     * @group Boolean
     */
    static difference(a: CrossSection|Polygons, b: CrossSection|Polygons):
    CrossSection;

    /**
     * Boolean intersection of the cross-sections a and b
     * @group Boolean
     */
    static intersection(a: CrossSection|Polygons, b: CrossSection|Polygons):
    CrossSection;

    /**
     * Boolean union of a list of cross-sections
     * @group Boolean
     */
    static union(polygons: readonly(CrossSection|Polygons)[]): CrossSection;

    /**
     * Boolean difference of the tail of a list of cross-sections from its head
     * @group Boolean
     */
    static difference(polygons: readonly(CrossSection|Polygons)[]): CrossSection;

    /**
     * Boolean intersection of a list of cross-sections
     */
    static intersection(polygons: readonly(CrossSection|Polygons)[]):
    CrossSection;

    // Convex Hulls

    /**
     * Compute the convex hull of the contours in this CrossSection.
     * @group Convex Hull
     */
    hull(): CrossSection;

    /**
     * Compute the convex hull of all points in a list of polygons/cross-sections.
     * @group Convex Hull
     */
    static hull(polygons: readonly(CrossSection|Polygons)[]): CrossSection;

    // Topological Operations

    /**
     * This operation returns a vector of CrossSections whose interiors are
     * disconnected, each containing one outline contour with zero or more
     * holes. Regions that touch only at points go in separate CrossSections.
     * @group Constructors
     */
    decompose(): CrossSection[];

    // Polygon Conversion

    /**
     * Create a 2d cross-section from a set of contours, reading them by the
     * even-odd rule: a sub-region is filled when its winding number is odd, so
     * overlapping an odd number of contours fills and overlapping an even number
     * leaves a hole. Use this to take input authored for an even-odd tool such
     * as OpenSCAD. The result is regularized like any other CrossSection, so
     * every later operation behaves the same.
     *
     * @param contours A set of closed paths describing zero or more complex
     * polygons.
     * @group Input & Output
     */
    static evenOdd(contours: Polygons): CrossSection;

    /**
     * Create a 2d cross-section from a set of contours, reading them by the
     * nonzero rule: a sub-region is filled when its signed winding number is
     * not zero. Both clockwise and counter-clockwise contours can enclose solid
     * regions; opposite windings cancel where their sum is zero. Unlike even-odd
     * fill, a winding of two remains filled. The result is regularized like any
     * other CrossSection, so every later operation behaves the same.
     *
     * @param contours A set of closed paths describing zero or more complex
     * polygons.
     * @group Input & Output
     */
    static nonZero(contours: Polygons): CrossSection;

    /**
     * Return the contours of this CrossSection as a list of simple polygons.
     * @group Input & Output
     */
    toPolygons(): SimplePolygon[];

    // Properties

    /**
     * Return the total area covered by complex polygons making up the
     * CrossSection.
     * @group Information
     */
    area(): number;

    /**
     * Returns the centroid of the CrossSection's area. It is NaN if the
     * CrossSection is empty or has no area beyond rounding error.
     * @group Information
     */
    centroid(): Vec2;

    /**
     * Returns the winding number of this CrossSection around each of the given
     * points: 1 for points inside and 0 for points outside, including in holes.
     * A point on or within rounding of the boundary may give either value. A
     * non-finite point gives 0.
     *
     * @param points The 2D query points.
     *
     * @group Information
     */
    windingNumber(points: Vec2[]): number[];

    /**
     * Does the CrossSection (not) have any contours?
     * @group Information
     */
    isEmpty(): boolean;

    /**
     * The number of vertices in the CrossSection.
     * @group Information
     */
    numVert(): number;

    /**
     * The number of contours in the CrossSection.
     * @group Information
     */
    numContour(): number;

    /**
     * Returns the axis-aligned bounding rectangle of all the CrossSection's
     * vertices.
     * @group Information
     */
    bounds(): Rect;

    // Memory

    /**
     * Frees the WASM memory of this CrossSection, since these cannot be
     * garbage-collected automatically.
     * @group Basics
     */
    delete(): void;
}

/**
 * Display a CrossSection in 3D space.
 *
 * A CrossSection object is two dimensional.  Attaching it as a node
 * allows it to be included in the final exported file, complete with
 * transformations.
 *
 * > [!NOTE]
 * >
 * > CrossSections are not -- and can never be -- manifold.  That means
 * > some exporters (like `.3mf`) will just skip over them entirely.
 *
 * @group Scene Graph
 */
export declare class CrossSectionGLTFNode extends BaseGLTFNode {
    crossSection?: CrossSection;
    material?: GLTFMaterial;
    private _runid?;
    constructor(parent?: BaseGLTFNode);
    clone(newParent?: BaseGLTFNode): CrossSectionGLTFNode;
    isEmpty(): boolean;
    /**
     * Get the runID for this node.
     * If there is no runID set, lazily assign one.
     *
     * We don't need these for regular operations, but they do help when
     * converting to meshes for export.
     * @internal
     */
    get runID(): number;
}

/**
 * @see {@link Manifold.status}
 */
export declare type ErrorStatus = 'NoError'|'NonFiniteVertex'|'NotManifold'|
'VertexOutOfBounds'|'PropertiesWrongLength'|'MissingPositionProperties'|
'MergeVectorsDifferentLengths'|'MergeIndexOutOfBounds'|
'TransformWrongLength'|'RunIndexWrongLength'|'FaceIDWrongLength'|
'InvalidConstruction'|'ResultTooLarge'|'InvalidTangents'|'Cancelled';

/**
 * Observe and control a long-running Manifold evaluation. Attach to a
 * Manifold via Manifold.withContext(); the next eager op invoked on the
 * result (status(), withPrecision(), getPrecision(), one of the refine*
 * family, hull(), convexDecomposition(), minkowskiSum() /
 * minkowskiDifference(), sweep(), or removeOverlaps()) snapshots the ctx and
 * reports progress / observes cancellation through it. Deferred ops (Boolean,
 * transforms, batch ops) ignore any attached ctx. Safe to read/write from any
 * thread/worker.
 *
 * Cancellation is permanent for a Manifold: once cancelled and detected,
 * the Manifold's status becomes 'Cancelled' and stays 'Cancelled'. The eager
 * ops above, other than status(), and the factories below then throw a
 * ManifoldError with code 'Cancelled'. Queries don't observe a cancel.
 */
export declare interface ExecutionContext {
    /** Request cancellation. Can be called from any context. Idempotent. */
    cancel(): void;
    /** Has cancellation been requested? */
    cancelled(): boolean;
    /**
     * Normalized progress in [0, 1]. Monotonic within an evaluation.
     * Returns 1 when no work has been scheduled (interpreted as trivially
     * complete -- e.g. a single-leaf manifold has nothing to evaluate).
     */
    progress(): number;

    // ctx-aware static factories: like new Manifold / levelSet, but
    // run under this context so progress / cancellation are observed (these ops
    // have no source Manifold to attach via Manifold.withContext).

    /**
     * Like `new Manifold`, observed/cancellable via this context.
     * Throws a ManifoldError for an invalid mesh, and with code 'Cancelled' on
     * cancel.
     */
    fromMesh(mesh: Mesh|Mesh64): Manifold;
    /**
     * Like {@link Manifold.levelSet}, observed/cancellable via this context.
     * Throws a ManifoldError with code 'Cancelled' on cancel.
     */
    levelSet(
    sdf: (point: Vec3) => number, bounds: Box, edgeLength: number,
    level?: number, tolerance?: number,
    range?: (box: Box) => boolean): Manifold;
    /**
     * Like {@link Manifold.levelSetBatch}, observed/cancellable via this
     * context. Throws a ManifoldError with code 'Cancelled' on cancel.
     */
    levelSetBatch(
    sdf: (points: Float64Array, values: Float64Array, count: number) => void,
    bounds: Box, edgeLength: number, level?: number,
    tolerance?: number): Manifold;

    // Memory

    /**
     * Frees the WASM memory of this ExecutionContext, since these cannot be
     * garbage-collected automatically.
     * @group Basics
     */
    delete(): void;
}

/**
 * Returns a quality that makes {@link Manifold.revolve} divide the given angle
 * into exactly this many divisions. Like revolve, it uses the angle's
 * magnitude, clamped to 360 degrees. A revolve of more than 120 degrees needs
 * at least two divisions, and of more than 240 degrees at least three, and a
 * tiny angle cannot get more divisions than the largest int count allows.
 * Past those limits it returns the closest count revolve allows. A non-finite
 * or zero angle, which revolve rejects, gives the default quality.
 *
 * @param divisions Number of divisions. Values below 1 are treated as 1.
 * @param degrees Angle revolve will sweep.
 */
export declare function forDivisions(divisions: number, degrees: number):
    {segments: number, minAngle: number, minEdgeLength: number};

/**
 * Get the current duruation of the animation, in seconds.
 */
export declare function getAnimationDuration(): number;

/**
 * Get the current animation frame rate.
 */
export declare function getAnimationFPS(): number;

/**
 * Get the current animation repeat mode.
 */
export declare function getAnimationMode(): AnimationMode;

/**
 * Get a list of GLTF nodes that have been created in this model.
 *
 * This function only works in scripts directly evaluated by the manifoldCAD
 * website or CLI. When called in an imported library it will always return an
 * empty array, and nodes created in libraries will not be included in the
 * result. This is intentional; libraries must not create geometry as a side
 * effect.
 *
 * @returns An array of GLTFNodes.
 */
export declare function getGLTFNodes(): BaseGLTFNode[];

/**
 * @inline
 * @internal
 */
export declare type GLTFAttribute = 'POSITION' | 'NORMAL' | 'TANGENT' | 'TEXCOORD_0' | 'TEXCOORD_1' | 'COLOR_0' | 'JOINTS_0' | 'WEIGHTS_0' | 'SKIP_1' | 'SKIP_2' | 'SKIP_3' | 'SKIP_4' | `TEXCOORD_${number}` | `COLOR_${number}` | `_${string}`;

/**
 * Define a material using the glTF metallic-roughness physically-based
 * rendering model. Materials can be applied to a model through `setMaterial()`,
 * or set as a {@link GLTFNode.material | GLTFNode property}.
 *
 * @see {@link https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#materials | glTF 2.0 Specification: Materials}
 * @see {@link https://physicallybased.info/ | Physically Based - The PBR values database}
 * @sortStrategy source-order
 * @group Material
 */
export declare interface GLTFMaterial {
    /**
     * Every vertex in a glTF Mesh has a set of attributes.
     * `POSITION` cannot be specified -- ManifoldCAD will set it internally.
     *
     * This array specifies how vertex properties are arranged in memory. If it
     * includes `NORMAL`, ManifoldCAD reads it from the channels directly after
     * position. For
     * example, `['TEXCOORD_0', 'NORMAL', 'SKIP_2', 'COLOR_0']` uses channels
     * 0-2 for position, 3-5 for surface normal, 6-7 for texture, ignores 8-9,
     * and uses 10-12 for color.
     *
     * Normals follow transforms only when they come from `calculateNormals()` or
     * a Mesh input whose corresponding runFlags bit 1 is set, or when
     * `flagNormals(true)` marks values supplied by `setProperties()`. In a morph
     * animation, all normals follow the surface.
     *
     * `NORMAL` is only exported for the parts of a mesh whose normals are
     * recorded that way. Others, such as the faces cut by a Manifold without
     * normals, or normals from `setProperties()` without `flagNormals(true)`,
     * are exported without normals, and viewers draw them flat.
     *
     * Some properties such as `TEXCOORD_0` or `COLOR_0` may be set when importing
     * a model that has a texture or material. An imported model also keeps its
     * other floating point attributes, such as `TEXCOORD_2`, `COLOR_1` or
     * application-specific ones like `_TEMPERATURE`, with as many channels as
     * they have in the file. `manifold.listAttributes()` lists them.
     *
     * A name that starts with an underscore, such as `_MEAN_CURVATURE`, is
     * exported as an application-specific attribute of one channel, or of as
     * many channels as the manifold given to `setMaterial()` already has for it.
     *
     * When vertex property `COLOR_0` is specified, it will be multiplied
     * against {@link baseColorFactor}.
     *
     * @see {@link https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#meshes-overview | glTF 2.0 Specification: Meshes Overview}
     * @see {@link https://manifoldcad.org/#Tetrahedron%20Puzzle | ManifoldCAD Example: Tetrahedron Puzzle}
     */
    attributes?: GLTFAttribute[];
    /**
     * Roughness of the material.
     * Ranges from 0 (smooth, specular) to 1.0 (rough, diffuse).
     *
     * @default 0.2
     */
    roughness?: number;
    /**
     * Metallic property of the material.
     * Ranges from 0 (dielectric, e.g.: yellow plastic) to 1.0 (conductor, e.g:
     * gold). Generally speaking materials are either one or the other and
     * intermediate values are just for blending.
     *
     * @default 1.0 // Metallic
     */
    metallic?: number;
    /**
     * Base colour of the material.
     * RGB values, ranging from 0 to 1.0.
     *
     * If the {@link attributes | attribute} `COLOR_0` is specifed, it will be
     * multiplied against `baseColorFactor`. In this case, use an appropriate
     * value like `[1.0, 1.0, 1.0]`.
     * @default [1.0, 1.0, 0.0] // Yellow
     */
    baseColorFactor?: [number, number, number];
    /**
     * Transparency of the material.
     * Ranges from 0 (fully transparent) to 1.0 (fully opaque).
     * @default 1.0 // Opaque
     */
    alpha?: number;
    /**
     * Render model as unlit or shadeless, as opposed to physically based
     * rendering.
     *
     * @see {@link https://github.com/KhronosGroup/gltf/tree/main/extensions/2.0/Khronos/KHR_materials_unlit | KHR_materials_unlit}
     * @see {@link https://gltf-transform.dev/modules/extensions/classes/KHRMaterialsUnlit | glTF Transform: KHRMaterialsUnlit}
     * @default false // Lit and shadowed.
     */
    unlit?: boolean;
    /**
     * Material name.  Will be passed through when exported.
     */
    name?: string;
    /**
     * If set, this material is a copy of another material on an in-memory glTF
     * model. This is used by `importManifold` and `importModel` to pass original
     * materials and textures through manifold.
     * @internal
     */
    sourceMaterial?: GLTFTransform.Material;
    /**
     * If set, this material is a copy of another material on an in-memory glTF
     * model. This is used by `importManifold` and `importModel` to pass original
     * materials and textures through manifold.
     * @internal
     */
    sourceRunID?: number;
    /**
     * The number of channels of each attribute in {@link attributes} that does
     * not have a fixed size, such as `TEXCOORD_2` or `_TEMPERATURE`.
     * @internal
     */
    attributeWidths?: Record<string, number>;
    /**
     * Treat this material as double sided.
     * This is implied for translucent materials (`alpha < 1.0`) and
     * CrossSections.
     * @internal
     */
    doubleSided?: boolean;
}

/**
 * Position a manifold model for later export.
 * @group Scene Graph
 */
export declare class GLTFNode extends BaseGLTFNode {
    manifold?: Manifold;
    /**
     * Fallback material for geometry runs that have no material assigned.
     * Use `setMaterial()` to replace materials already assigned to the manifold,
     * including materials registered by `importManifold()`.
     */
    material?: GLTFMaterial;
    /**
     * Warp this node's mesh at the start of the animation. The function gets
     * each vertex position of `manifold` and changes it in place. The mesh is
     * interpolated from these positions to its own, or to `morphEnd`'s. The
     * node's transform is applied after the morph.
     *
     * Only this node is morphed: other nodes using the same `manifold` can have
     * their own morph, or none.
     */
    morphStart?: (v: Vec3) => void;
    /**
     * Warp this node's mesh at the end of the animation. See `morphStart`.
     */
    morphEnd?: (v: Vec3) => void;
    clone(newParent?: BaseGLTFNode): GLTFNode;
    isEmpty(): boolean;
}

/**
 * Import a model, and convert it to a Manifold object for manipulation.
 *
 * The original imported model may consist of an entire tree of nodes, each of
 * which may or may not be manifold.  This method will convert each child node,
 * and then union the results together.  If a child node has no mesh, the mesh
 * has no geometry, or the mesh is not manifold, that child node will be
 * silently excluded.
 *
 * The result has float relative precision, since the file does not store a
 * precision. Use `withPrecision()` to change it.
 */
export declare function importManifold(source: string | Blob | URL | ArrayBuffer, options?: ImportOptions): Promise<Manifold>;

/**
 * Import a model, for display only.
 */
export declare function importModel(source: string | Blob | URL | ArrayBuffer, options?: ImportOptions): Promise<VisualizationGLTFNode>;

/**
 * @group Management
 * @inline
 * @internal
 */
export declare interface ImportOptions {
    /**
     * Use `mimetype` to determine the format of the imported model, rather than
     * inferring it.
     */
    mimetype?: string;
    /**
     * When an imported model is not manifold, try closing gaps smaller than
     * tolerance, in millimeters, in an effort to make it manifold.
     */
    tolerance?: number;
}

/**
 * Is this module running in manifoldCAD.org or the ManifoldCAD CLI?
 *
 * @returns boolean
 * @group Information
 */
export declare function isManifoldCAD(): boolean

export declare type JoinType = 'Square'|'Round'|'Miter'|'Bevel';

/**
 * This library's internal representation of an oriented, 2-manifold, triangle
 * mesh - a simple boundary-representation of a solid object. Use this class to
 * store and operate on solids, and use Mesh for input and output.
 *
 * In addition to storing geometric data, a Manifold can also store an arbitrary
 * number of vertex properties. These could be anything, e.g. normals, UV
 * coordinates, colors, etc, but this library is completely agnostic. All
 * properties are merely float values indexed by channel number. It is up to the
 * user to associate channel numbers with meaning.
 *
 * Manifold allows vertex properties to be shared for efficient storage, or to
 * have multiple property verts associated with a single geometric vertex,
 * allowing sudden property changes, e.g. at Boolean intersections, without
 * sacrificing manifoldness.
 *
 * Manifolds also keep track of their relationships to their inputs, via
 * OriginalIDs and the faceIDs and transforms accessible through Mesh. This
 * allows object-level properties to be re-associated with the output after many
 * operations, particularly useful for materials. Since separate object's
 * properties are not mixed, there is no requirement that channels have
 * consistent meaning between different inputs.
 *
 * Booleans and transforms are lazy: they never throw, and an error in their
 * input or result shows up when the Manifold is next evaluated. Calls that
 * evaluate a Manifold throw a {@link ManifoldError} when it has an error, but
 * never evaluate one just to check. Calls that return Manifolds check their
 * results, and other calls, such as queries and getMesh(), check their Manifold
 * inputs. Invalid parameters, such as a negative size, give
 * 'InvalidConstruction'. Empty input, such as an empty CrossSection, gives an
 * empty Manifold with no error. Use {@link status} to check a lazy result
 * without an exception.
 *
 * @see {@link https://manifoldcad.org/docs/html/classmanifold_1_1_manifold.html | C++ API: Manifold Class Reference}
 * @group Basics
 */
export declare class Manifold {
    /**
     * Convert a Mesh into a Manifold, retaining its properties and merging only
     * the positions according to the merge vectors. Throws a ManifoldError, with
     * the error status as its code, if the mesh is invalid or the result is not
     * an oriented 2-manifold. Triangles with a repeated vertex after merging are
     * dropped. Other degenerate triangles are kept. Use removeDegenerates() to
     * collapse them. For cancellable ingest that reports progress, use
     * {@link ExecutionContext.fromMesh}.
     *
     * All fields are read, making this structure suitable for a lossless
     * round-trip of data from getMesh(). For multi-material input, use
     * reserveIDs() to set a unique originalID for each material, and sort the
     * materials into triangle runs.
     *
     * A Mesh64 is read in double precision, so the input positions are not
     * rounded to float. A plain object is read as a Mesh. To read a plain object
     * in double precision, wrap it with new Mesh64(obj).
     *
     * The result has relative precision float epsilon, about 1.2e-7, for a Mesh
     * and {@link MIN_RELATIVE_PRECISION} (1e-12) for a Mesh64. Precision is not
     * stored in the mesh, so use {@link withPrecision} to change it.
     *
     * @group Basics
     */
    constructor(mesh: Mesh|Mesh64);

    // Shapes

    /**
     * Constructs a tetrahedron centered at the origin with one vertex at (1,1,1)
     * and the rest at similarly symmetric points.
     * @group Constructors
     */
    static tetrahedron(): Manifold;

    /**
     * Constructs a unit cube (edge lengths all one), by default in the first
     * octant, touching the origin.
     *
     * @param size The X, Y, and Z dimensions of the box.
     * @param center Set to true to shift the center to the origin.
     * @group Constructors
     */
    static cube(size?: Readonly<Vec3>|number, center?: boolean): Manifold;

    /**
     * A convenience constructor for the common case of extruding a circle. Can
     * also form cones if both radii are specified.
     *
     * @param height Z-extent
     * @param radiusLow Radius of bottom circle. Must be positive.
     * @param radiusHigh Radius of top circle. Can equal zero. Default is equal to
     * radiusLow.
     * @param quality How many line segments to use around the circle, see
     * {@link CircularQuality}.
     * @param center Set to true to shift the center to the origin. Default is
     * origin at the bottom.
     * @group Constructors
     */
    static cylinder(
    height: number, radiusLow: number, radiusHigh?: number,
    quality?: CircularQuality, center?: boolean): Manifold;

    /**
     * Constructs a geodesic sphere of a given radius.
     *
     * @param radius Radius of the sphere. Must be positive.
     * @param quality Number of segments in a full circle, see
     * {@link CircularQuality}. This number will always be rounded up to the
     * nearest factor of four, as this sphere is constructed by refining an
     * octahedron. This means there are a circle of vertices on all three of the
     * axis planes.
     * @group Constructors
     */
    static sphere(radius: number, quality?: CircularQuality): Manifold;

    // Extrusions from 2d shapes

    /**
     * Constructs a manifold from a set of polygons/cross-section by extruding
     * them along the Z-axis.
     *
     * @param polygons A set of non-overlapping polygons to extrude.
     * @param height Z-extent of extrusion.
     * @param nDivisions Number of extra copies of the crossSection to insert into
     * the shape vertically; especially useful in combination with twistDegrees to
     * avoid interpolation artifacts. Default is none.
     * @param twistDegrees Amount to twist the top crossSection relative to the
     * bottom, interpolated linearly for the divisions in between.
     * @param scaleTop Amount to scale the top (independently in X and Y). A
     * single number scales X and Y equally. If the scale is {0, 0}, a pure cone
     * is formed with only a single vertex at the top. Default {1, 1}.
     * @param center If true, the extrusion is centered on the z-axis through the
     *     origin
     * as opposed to resting on the XY plane as is default.
     * @group Polygons
     */
    static extrude(
    polygons: CrossSection|Polygons, height: number, nDivisions?: number,
    twistDegrees?: number, scaleTop?: Readonly<Vec2>|number,
    center?: boolean): Manifold;

    /**
     * Constructs a manifold from a set of polygons/cross-section by revolving
     * them around the Y-axis and then setting this as the Z-axis of the resulting
     * manifold. If the polygons cross the Y-axis, only the part on the positive X
     * side is used. Geometrically valid input will result in geometrically valid
     * output.
     *
     * @param polygons A set of non-overlapping polygons to revolve.
     * @param quality Number of segments in a full circle, see
     * {@link CircularQuality}. A partial revolve uses the matching fraction of
     * it, rounded up, ignoring an excess of one unit in the last place. For an
     * exact number of divisions, use {@link forDivisions}.
     * @param revolveDegrees Number of degrees to revolve. Must be finite and
     * nonzero. A negative value revolves the other way. Default is 360 degrees.
     * @group Polygons
     */
    static revolve(
    polygons: CrossSection|Polygons, quality?: CircularQuality,
    revolveDegrees?: number): Manifold;

    // Signed Distance Functions

    /**
     * Constructs a level-set manifold from the input Signed-Distance Function
     * (SDF). This uses a form of Marching Tetrahedra (akin to Marching Cubes, but
     * better for manifoldness). Instead of using a cubic grid, it uses a
     * body-centered cubic grid (two shifted cubic grids). This means if your
     * function's interior exceeds the given bounds, you will see a kind of
     * egg-crate shape closing off the manifold, which is due to the underlying
     * grid.
     *
     * Prefer levelSetBatch() for performance: this makes one call from WASM into
     * JS per point.
     *
     * @param sdf The signed-distance function which returns the signed distance
     *     of
     * a given point in R^3. Positive values are inside, negative outside.
     * @param bounds An axis-aligned box that defines the extent of the grid.
     * @param edgeLength Approximate maximum edge length of the triangles in the
     * final result. This affects grid spacing, and hence has a strong effect on
     * performance.
     * @param level You can inset your Mesh by using a positive value, or outset
     * it with a negative value.
     * @param tolerance Ensure each vertex is within this distance of the true
     * surface. Defaults to -1, which will return the interpolated
     * crossing-point based on the two nearest grid points. Small positive values
     * will require more sdf evaluations per output vertex.
     * @param range Return true to skip a box only if the SDF is strictly above
     * or strictly below the level throughout the box. Return false if unsure.
     * Skipping a crossing can omit geometry or cause an InvalidConstruction
     * error.
     * @group Functions
     */
    static levelSet(
    sdf: (point: Vec3) => number, bounds: Box, edgeLength: number,
    level?: number, tolerance?: number,
    range?: (box: Box) => boolean): Manifold;

    /**
     * The same as levelSet(), but the sdf is evaluated on many points per call,
     * which saves a call from WASM into JS per point. The result is the same as
     * levelSet() with the equivalent per-point function.
     *
     * @param sdf Writes the signed distance of each point to values. points
     *     holds count points as x, y, z triples, and values has count entries.
     *     It is called with chunks of up to 65536 points, including for the
     *     surface refinement a positive tolerance asks for.
     * @param bounds See levelSet().
     * @param edgeLength See levelSet().
     * @param level See levelSet().
     * @param tolerance See levelSet().
     * @group Functions
     */
    static levelSetBatch(
    sdf: (points: Float64Array, values: Float64Array, count: number) => void,
    bounds: Box, edgeLength: number, level?: number,
    tolerance?: number): Manifold;

    // Transformations

    /**
     * Transform this Manifold in space. Stored in column-major order. This
     * operation can be chained. Transforms are combined and applied lazily.
     *
     * @param m The affine transformation matrix to apply to all the vertices. The
     *     last row is ignored.
     * @group Transformations
     */
    transform(m: Mat4): Manifold;

    /**
     * Move this Manifold in space. This operation can be chained. Transforms are
     * combined and applied lazily.
     *
     * @param v The vector to add to every vertex.
     * @group Transformations
     */
    translate(v: Readonly<Vec3>): Manifold;
    translate(x: number, y?: number, z?: number): Manifold;

    /**
     * Applies an Euler or Tait-Bryan angle rotation to the manifold.  This
     * operation can be chained. Transforms are combined and applied lazily.
     *
     * We use degrees so that we can minimize rounding error, and eliminate it
     * completely for any multiples of 90 degrees. Additionally, more efficient
     * code paths are used to update the manifold when the transforms only rotate
     * by multiples of 90 degrees.
     *
     * From the reference frame of the model being rotated, rotations are applied
     * in *z-y'-x"* order. That is yaw first, then pitch and finally roll.
     *
     * From the global reference frame, a model will be rotated in *x-y-z* order.
     * That is about the global X axis, then global Y axis, and finally global Z.
     *
     * @param v [X, Y, Z] rotation in degrees.
     * @group Transformations
     */
    rotate(v: Readonly<Vec3>): Manifold;
    rotate(x: number, y?: number, z?: number): Manifold;

    /**
     * Scale this Manifold in space. This operation can be chained. Transforms are
     * combined and applied lazily.
     *
     * @param v The vector to multiply every vertex by per component.
     * @group Transformations
     */
    scale(v: Readonly<Vec3>|number): Manifold;

    /**
     * Mirror this Manifold over the plane described by the unit form of the given
     * normal vector. A zero or non-finite normal gives status
     * 'InvalidConstruction'. This operation can be chained. Transforms are
     * combined and applied lazily.
     *
     * @param normal The normal vector of the plane to be mirrored over
     * @group Transformations
     */
    mirror(normal: Readonly<Vec3>): Manifold;

    /**
     * This function does not change the topology, but allows the vertices to be
     * moved according to any arbitrary input function. It is easy to create a
     * function that warps a geometrically valid object into one which overlaps,
     * but that is not checked here, so it is up to the user to choose their
     * function with discretion. removeOverlaps() resolves them. Throws a
     * ManifoldError if the result has an error status, such as a non-finite
     * vertex, and rethrows any error from warpFunc.
     *
     * Clears smoothing tangents and recorded-normal flags. Preserves all property
     * values, including previous normals, which may no longer match the warped
     * surface. Call calculateNormals()
     * and smoothByNormals() again to smooth the warped geometry, or use
     * transform() to preserve smoothing under an affine change.
     *
     * @param warpFunc A function that modifies a given vertex position.
     * @group Functions
     */
    warp(warpFunc: (vert: Vec3) => void): Manifold;

    /**
     * Batch version of warp(). The callback receives a flat array of xyzxyz...
     * (length = count * 3) and may modify it in-place. Clears smoothing tangents
     * and recorded-normal flags while preserving property values, and throws
     * like warp().
     * @group Functions
     */
    warpBatch(warpFunc: (verts: Float64Array, count: number) => void): Manifold;

    /**
     * Smooths out the Manifold by filling in the halfedgeTangent vectors. The
     * geometry will remain unchanged until refine(), refineToLength() or
     * refineToTolerance() is called to interpolate the surface. This version
     * uses standard vertex normal properties to define the tangent vectors. Fewer
     * than three properties count as missing normals. Any vertex where multiple
     * normals exist and don't agree will result in a sharp edge.
     *
     * The normals are read in the current frame of this Manifold. They only
     * follow earlier transforms if they were recorded, see flagNormals().
     * @group Smoothing
     */
    smoothByNormals(): Manifold;

    /**
     * Increase the density of the mesh by splitting every edge into n pieces. For
     * instance, with n = 2, each triangle will be split into 4 triangles. These
     * will all be coplanar (and will not be immediately collapsed) unless the
     * Mesh/Manifold has halfedgeTangents specified (e.g. from
     * smoothByNormals()), in which case the new vertices will be moved to the
     * interpolated surface according to their barycentric coordinates.
     *
     * @param n The number of pieces to split every edge into. Must be > 1.
     * @group Smoothing
     */
    refine(n: number): Manifold;

    /**
     * Increase the density of the mesh by splitting each edge into pieces of
     * roughly the input length. Interior verts are added to keep the rest of the
     * triangulation edges also of roughly the same length. If halfedgeTangents
     * are present (e.g. from smoothByNormals()), the new vertices will be
     * moved to the interpolated surface according to their barycentric
     * coordinates.
     *
     * @param length The length that edges will be broken down to. Its sign is
     * ignored, and zero or NaN is an error.
     * @group Smoothing
     */
    refineToLength(length: number): Manifold;

    /**
     * Increase the density of the mesh by splitting each edge into pieces such
     * that any point on the resulting triangles is roughly within tolerance of
     * the smoothly curved surface defined by the tangent vectors. This means
     * tightly curving regions will be divided more finely than smoother regions.
     * If halfedgeTangents are not present, the result will simply be a copy of
     * the original. Quads will ignore their interior triangle bisector.
     *
     * @param tolerance The desired maximum distance between the faceted mesh
     * produced and the exact smoothly curving surface. All vertices are exactly
     * on the surface, within rounding error. Its sign is ignored, and zero or NaN
     * is an error.
     * @group Smoothing
     */
    refineToTolerance(tolerance: number): Manifold;

    /**
     * Create a new copy of this manifold with updated vertex properties by
     * supplying a function that takes the existing position and properties as
     * input. You may specify any number of output properties, allowing creation
     * and removal of channels. Note: undefined behavior will result if you read
     * past the number of input properties or write past the number of output
     * properties.
     *
     * @param numProp The new number of properties per vertex.
     * @param propFunc A function that modifies the properties of a given vertex.
     * @group Properties
     */
    setProperties(
    numProp: number,
    propFunc: (newProp: number[], position: Vec3, oldProp: number[]) => void):
    Manifold;

    /**
     * Curvature is the inverse of the radius of curvature, and signed such that
     * positive is convex and negative is concave. There are two orthogonal
     * principal curvatures at any point on a manifold, with one maximum and the
     * other minimum. Gaussian curvature is their product, while mean
     * curvature is their sum. This approximates them for every vertex and assigns
     * them as vertex properties on the given channels.
     *
     * @param gaussianIdx The property channel index in which to store the
     *     Gaussian curvature. An index < 0 will be ignored (stores nothing). The
     *     property set will be automatically expanded to include the channel
     *     index specified.
     * @param meanIdx The property channel index in which to store the mean
     *     curvature. An index < 0 will be ignored (stores nothing). The property
     *     set will be automatically expanded to include the channel index
     *     specified.
     * @group Properties
     */
    calculateCurvature(gaussianIdx: number, meanIdx: number): Manifold;

    /**
     * Fills in vertex properties for normal vectors, calculated from the mesh
     * geometry. Flat faces composed of three or more triangles will remain flat.
     *
     * Normals are stored in the first three extra property channels. The
     * Manifold records them so a subsequent getMesh() returns world-frame
     * normals. To record normals written with setProperties(), use
     * flagNormals().
     *
     * @param minSharpAngle Any edges with angles greater than this value will
     * remain sharp, getting different normal vector properties on each side of
     * the edge. Default is 52.5 degrees. With a value of zero, the model is
     * faceted and all normals match their triangle normals, but in this case it
     * would be better not to calculate normals at all.
     * @group Properties
     */
    calculateNormals(minSharpAngle?: number): Manifold;

    /**
     * Sets whether the first three extra property channels are recorded as vertex
     * normals. No property values change. Recorded normals follow transforms and
     * Booleans, while other properties do not.
     *
     * calculateNormals() already records the normals it writes. Use this for
     * normals that you write with setProperties(), before any transform they
     * should follow. They should be outward unit vectors in the current frame of
     * this Manifold, or zero if missing.
     *
     * This does nothing if there are fewer than three extra property channels.
     *
     * @param hasNormals True to record the channels as normals, false to treat
     * them as ordinary properties.
     * @group Properties
     */
    flagNormals(hasNormals: boolean): Manifold;

    // Boolean Operations

    /**
     * Boolean union
     *
     * @group Boolean
     */
    add(other: Manifold): Manifold;

    /**
     * Boolean difference
     *
     * @group Boolean
     */
    subtract(other: Manifold): Manifold;

    /**
     * Boolean intersection
     *
     * @group Boolean
     */
    intersect(other: Manifold): Manifold;

    /**
     * Boolean union of the manifolds a and b
     *
     * @group Boolean
     */
    static union(a: Manifold, b: Manifold): Manifold;

    /**
     * Boolean difference of the manifold b from the manifold a
     *
     * @group Boolean
     */
    static difference(a: Manifold, b: Manifold): Manifold;

    /**
     * Boolean intersection of the manifolds a and b
     *
     * @group Boolean
     */
    static intersection(a: Manifold, b: Manifold): Manifold;

    /**
     * Boolean union of a list of manifolds
     *
     * @group Boolean
     */
    static union(manifolds: readonly Manifold[]): Manifold;

    /**
     * Boolean difference of the tail of a list of manifolds from its head
     *
     * @group Boolean
     */
    static difference(manifolds: readonly Manifold[]): Manifold;

    /**
     * Boolean intersection of a list of manifolds
     *
     * @group Boolean
     */
    static intersection(manifolds: readonly Manifold[]): Manifold;

    /**
     * Split cuts this manifold in two using the cutter manifold. The first result
     * is the intersection, second is the difference. This is more efficient than
     * doing them separately.
     *
     * @param cutter
     * @group Boolean
     */
    split(cutter: Manifold): [Manifold, Manifold];

    /**
     * Convenient version of split() for a half-space.
     *
     * @param normal This vector is normal to the cutting plane and its length
     *     does
     * not matter. The first result is in the direction of this vector, the second
     * result is on the opposite side.
     * @param originOffset The distance of the plane from the origin in the
     * direction of the normal vector. Default 0.
     * @group Boolean
     */
    splitByPlane(normal: Readonly<Vec3>, originOffset?: number):
    [Manifold, Manifold];

    /**
     * Removes everything behind the given half-space plane.
     *
     * @param normal This vector is normal to the cutting plane and its length
     *     does not matter. The result is in the direction of this vector from the
     *     plane.
     * @param originOffset The distance of the plane from the origin in the
     *     direction of the normal vector. Default 0.
     *
     * @group Boolean
     */
    trimByPlane(normal: Readonly<Vec3>, originOffset?: number): Manifold;

    /**
     * Compute the minkowski sum of this manifold with another.
     * This corresponds to the morphological dilation of the manifold.
     *
     * @param other The other manifold to minkowski sum to this one.
     * @group Boolean
     */
    minkowskiSum(other: Manifold): Manifold;

    /**
     * Subtract the sweep of the other manifold across this manifold's surface.
     * This corresponds to the morphological erosion of the manifold.
     *
     * @param other The other manifold to minkowski subtract from this one.
     * @group Boolean
     */
    minkowskiDifference(other: Manifold): Manifold;

    /**
     * The space that this manifold passes through while it moves along a path.
     *
     * Between two poses each vert moves in a straight line, so use enough of them
     * for turns. A large face that turns can reach a bit too far, so split it
     * with refineToLength() first if that matters. If it only moves, the result
     * is exact.
     *
     * Each point of the result has the properties of the point that came there,
     * without normals.
     *
     * @param path The poses in order. Each can move, turn, scale and shear. A
     *     scale of zero is fine, but a pose that mirrors throws an error with the
     *     code InvalidConstruction. For a closed loop, repeat the first pose at
     *     the end.
     * @group Functions
     */
    sweep(path: readonly Readonly<Mat4>[]): Manifold;

    /**
     * The space that this manifold passes through while it changes its shape.
     *
     * The function gives each vert its own way, so that a solid can bend, twist
     * or turn into another one while it moves. It is called for each vert at the
     * times 0, 1 / numSteps, ..., 1. In between each vert moves in a straight
     * line, so use enough steps, and split large faces with refineToLength()
     * first.
     *
     * Each point of the result has the properties of the point that came there,
     * without normals.
     *
     * The result never overlaps itself, even if the function makes the solid do
     * so for a while. Where that turns parts of it inside out, they also count as
     * space that it passes through. Only if they are already inside out at time
     * 0, some of the space there can be missing.
     *
     * @param numSteps The number of steps, at least one.
     * @param warpFunc A function that modifies a given vertex position. It also
     *     gets the time from 0 to 1. A solid that is inside out as a whole at one
     *     of the times throws an error with the code InvalidConstruction.
     * @group Functions
     */
    sweep(numSteps: number, warpFunc: (vert: Vec3, time: number) => void):
    Manifold;

    /**
     * Batch version of sweep() with a function. The callback is called once for
     * each time. It receives a flat array of xyzxyz... (length = count * 3) and
     * may modify it in-place.
     * @group Functions
     */
    sweepBatch(
    numSteps: number,
    warpFunc: (verts: Float64Array, count: number, time: number) => void):
    Manifold;

    /**
     * Resolves the places where this manifold overlaps itself, for example after
     * a warp() or because the input mesh already does.
     *
     * The surface is closed, even if it crosses itself, so it winds around each
     * point a whole number of times. The result is the space where that number is
     * positive: parts that overlap or contain each other become one solid. Parts
     * that are inside out take away from the others, and vanish where there is
     * nothing to take. Solids that only touch in an edge or a vert stay apart, as
     * separate components.
     *
     * If nothing overlaps or touches, the result is this manifold, unchanged.
     * Faces that touch within the precision are joined, as in a Boolean, and
     * properties are kept in the same way.
     *
     * Where many faces touch or cross in one place, rounding leaves some limits:
     * the result can still cross itself by a tiny bit, or keep a sheet without a
     * volume, and calling this again can change the mesh there. Parts of less
     * than about 100 times the precision can get lost.
     *
     * @group Cleanup
     */
    removeOverlaps(): Manifold;

    /**
     * Returns the cross section of this object parallel to the X-Y plane at the
     * specified height. Using a height equal to the bottom
     * of the bounding box will return the bottom faces, while using a height
     * equal to the top of the bounding box will return empty.
     *
     * @param height Z-level of slice. Default 0.
     * @group Polygons
     */
    slice(height?: number): CrossSection;

    /**
     * Returns a cross section representing the projected outline of this object
     * onto the X-Y plane.
     *
     * @group Polygons
     */
    project(): CrossSection;

    // Convex Hulls

    /**
     * Compute the convex hull of all points in this Manifold. Its vertices keep
     * their properties.
     *
     * @group Convex Hull
     */
    hull(): Manifold;

    /**
     * Compute the convex hull of all points contained within a set of Manifolds
     * and point vectors. The hull uses the smallest precision among the
     * non-empty input Manifolds. Without point vectors, the vertices keep their
     * properties.
     *
     * @group Convex Hull
     */
    static hull(points: readonly(Manifold|Vec3)[]): Manifold;

    /**
     * Split this Manifold into convex pieces, by cutting it along planes through
     * its concave edges. The pieces do not overlap and together fill the same
     * space, to within epsilon. They have no properties, and their number is not
     * necessarily the fewest possible.
     *
     * The surface should not cross itself by more than epsilon. The pieces are
     * still convex if it does, but there they can overlap, fill too much or
     * leave parts out.
     *
     * An exact decomposition of a curved concave surface needs about one piece
     * for each of its facets. A tolerance gives far fewer pieces, by letting each
     * one be the convex hull of a part that is only nearly convex.
     *
     * @param tolerance How far the pieces may extend beyond the surface of this
     * Manifold. They then overlap each other as well. They always cover all of
     * it. The default gives an exact decomposition.
     *
     * @group Convex Hull
     */
    convexDecomposition(tolerance?: number): Manifold[];

    // Topological Operations

    /**
     * This operation returns a vector of Manifolds that are topologically
     * disconnected. If everything is connected, the vector is length one,
     * containing a copy of the original.
     *
     * @group Constructors
     */
    decompose(): Manifold[];

    // Property Access

    /**
     * Does the Manifold have any triangles? An errored Manifold is invalid, not
     * empty, so this throws a ManifoldError for it, like the other queries. Use
     * {@link status} to check for an error without throwing.
     * @group Information
     */
    isEmpty(): boolean;

    /**
     * The number of vertices in the Manifold.
     * @group Information
     */
    numVert(): number;

    /**
     * The number of triangles in the Manifold.
     * @group Information
     */
    numTri(): number;

    /**
     * The number of edges in the Manifold.
     * @group Information
     */
    numEdge(): number;

    /**
     * The number of properties per vertex in the Manifold.
     * @group Information
     */
    numProp(): number;

    /**
     * The number of property vertices in the Manifold. This will always be >=
     * numVert, as some physical vertices may be duplicated to account for
     * different properties on different neighboring triangles.
     * @group Information
     */
    numPropVert(): number

    /**
     * Returns the axis-aligned bounding box of all the Manifold's vertices.
     * @group Information
     */
    boundingBox(): Box;

    /**
     * Return a simplified copy of the manifold. The tolerance controls the local
     * error when collapsing edges, measured relative to nearby face planes.
     * Simplification tends to remove features thinner than the tolerance.
     *
     * @param tolerance Simplification tolerance, lower-bounded by the manifold's
     *     epsilon.
     * @group Cleanup
     */
    simplify(tolerance?: number): Manifold;

    /**
     * Returns a copy of the manifold with all degenerate triangles removed, as
     * well as collapsing coplanar edges that are not important boundaries.
     *
     * @group Cleanup
     */
    removeDegenerates(): Manifold;

    /**
     * The genus is a topological property of the manifold, representing the
     * number of "handles". A sphere is 0, torus 1, etc. It is only meaningful for
     * a single mesh, so it is best to call decompose() first.
     * @group Information
     */
    genus(): number;

    /**
     * Returns the surface area of the manifold.
     *
     * @group Measurement
     */
    surfaceArea(): number;

    /**
     * Returns the volume of the manifold. Negative volume is considered a class
     * of overlapped geometry and should be avoided as much as self-intersection.
     *
     * @group Measurement
     */
    volume(): number;

    /**
     * Returns the centroid of the manifold's volume, which is the center of mass
     * if the density is even. It is NaN if the manifold is empty or has no volume
     * beyond rounding error.
     *
     * @group Measurement
     */
    centroid(): Vec3;

    /**
     * Returns the minimum gap between two manifolds. Returns a float between
     * 0 and searchLength.
     *
     * @group Measurement
     */
    minGap(other: Manifold, searchLength: number): number;

    /**
     * Cast a ray segment, returning all hits sorted by distance.
     *
     * @param origin The start point of the ray segment.
     * @param endpoint The end point of the ray segment.
     * @returns Array of RayHit sorted by distance, empty on miss.
     *
     * @group Measurement
     */
    rayCast(origin: Vec3, endpoint: Vec3): RayHit[];

    /**
     * Returns the closest surface point for each query point, in input order.
     * The distance is infinite for an empty manifold or a non-finite point.
     *
     * @group Measurement
     */
    nearestPoint(points: Vec3[]): RayHit[];

    /**
     * Returns the winding number of this manifold around each of the given
     * points. Returns 0 for points outside and 1 for points
     * inside a non-overlapped manifold. Any other values indicate overlapping
     * regions, e.g. -1 for inverted regions, 2 for double-enclosed regions.
     *
     * @param points The 3D query points.
     *
     * @group Measurement
     */
    windingNumber(points: Vec3[]): number[];



    /**
     * Returns the reason for an error that made this Manifold empty, evaluating
     * it under its attached context. This is the way to check a lazy result,
     * such as a Boolean or transform, without an exception, and it never throws.
     * The status carries on through later operations like NaN propagation, so an
     * error doesn't get mysteriously lost. A cancelled evaluation gives
     * 'Cancelled'. Empty Manifolds may still show NoError, for instance the
     * intersection of non-overlapping meshes.
     *
     * @group Information
     */
    status(): ErrorStatus;

    /**
     * Returns a copy of this Manifold with the given ExecutionContext attached.
     * The attachment is consumed by the next eager op invoked on the result:
     * status(), withPrecision() or getPrecision() for a deferred CSG tree,
     * refine() / refineToLength() / refineToTolerance(), hull(),
     * convexDecomposition(), minkowskiSum() / minkowskiDifference(), sweep(), or
     * removeOverlaps(). Deferred ops (Boolean operators, transforms, batch ops)
     * ignore any attached ctx and produce a result with no attached ctx. See
     * ExecutionContext for the full model.
     *
     * @group Information
     */
    withContext(ctx: ExecutionContext): Manifold;

    /**
     * Evaluates this Manifold and returns it with the given relative precision,
     * which defines what counts as coplanar or degenerate. The geometry is not
     * recomputed: the precision applies only to later operations. Booleans and
     * other operations on several Manifolds use the smallest precision among
     * their non-empty inputs.
     *
     * @param relPrecision The relative precision. 0, negative values, NaN and
     * infinity give float epsilon. Positive values below
     * {@link MIN_RELATIVE_PRECISION} (1e-12) are raised to it, so pass it for the
     * finest.
     * @group Information
     */
    withPrecision(relPrecision: number): Manifold;

    /**
     * Returns the relative precision of this Manifold. A Manifold made from a
     * Mesh or built by a factory such as cube(), extrude(), levelSet() or hull()
     * of points has float epsilon, about 1.2e-7. One made from a Mesh64 has
     * {@link MIN_RELATIVE_PRECISION} (1e-12). withPrecision() sets it, other
     * operations on one Manifold keep it, and operations on several take the
     * smallest among their non-empty inputs. An empty Boolean or Minkowski result
     * takes the smallest among all its inputs.
     *
     * @group Information
     */
    getPrecision(): number;

    // Export

    /**
     * Returns a Mesh that is designed to easily push into a renderer, including
     * all interleaved vertex properties that may have been input. It also
     * includes relations to all the input meshes that form a part of this result
     * and the transforms applied to each.
     *
     * For each run that records normals (runFlags bit 1), the first three extra
     * property channels contain world-frame normals. Non-original results
     * normalize them for graphics output. Unflagged values in those channels are
     * ordinary properties. To have normals follow transforms, call
     * calculateNormals() or flagNormals() on every operand, or import a Mesh with
     * runFlags bit 1 set.
     * @group Input & Output
     */
    getMesh(): Mesh;

    /**
     * Like getMesh(), but returns the full double precision used internally
     * (MeshGL64): vertProperties, runTransform and halfedgeTangent are
     * Float64Array.
     * @group Input & Output
     */
    getMesh64(): Mesh64;

    // ID Management

    /**
     * This removes all relations (originalID, faceID, transform) to ancestor
     * meshes and this new Manifold is marked an original. It also recreates faces
     * - these don't get joined at boundaries where originalID changes, so the
     * reset may allow triangles of flat faces to be further collapsed with
     * removeDegenerates().
     *
     * If only some of the input recorded normals, the result keeps two runs
     * with this ID, one for the triangles with normals and one for the rest.
     *
     * @param id The ID to assign to this manifold. If negative (the default), a
     *     new ID is assigned. Use zero to match all default-constructed
     *     manifolds, thus not keeping track of the joints between input
     *     manifolds. Ensure separate IDs are used for mesh inputs containing
     *     properties, generally by calling this function without arguments just
     *     after construction.
     * @group Properties
     */
    asOriginal(id?: number): Manifold;

    /**
     * If this mesh is an original, this returns its ID that can be referenced
     * by product manifolds. If this manifold is a product, this
     * returns -1.
     *
     * @group Properties
     */
    originalID(): number;

    /**
     * Returns the first of n sequential new unique mesh IDs for marking sets of
     * triangles that can be looked up after further operations. Assign to
     * Mesh.runOriginalID vector.
     *
     * @group Properties
     */
    static reserveIDs(count: number): number;

    // Memory

    /**
     * Frees the WASM memory of this Manifold, since these cannot be
     * garbage-collected automatically.
     * @group Basics
     */
    delete(): void;
}

/**
 * The error thrown when a call evaluates a Manifold that has an error status.
 * Constructors and calls that return Manifolds throw for an errored result, for
 * example the Manifold constructor on an invalid mesh, cube() with a negative
 * size, or warp() when the result has a non-finite vertex. Queries throw for an
 * errored input. Booleans, transforms, trimByPlane(), withContext(), status()
 * and CrossSection operations other than extrude(), revolve() and sweep() never
 * throw.
 * A detected cancel throws with code 'Cancelled'. Its message is a short
 * description of the status.
 *
 * @group Basics
 */
export declare class ManifoldError extends Error {
    /**
     * @param code The error status.
     */
    constructor(code: ErrorStatus);

    /**
     * Always 'ManifoldError'.
     */
    name: 'ManifoldError';

    /**
     * The error status that caused this error.
     */
    code: ErrorStatus;
}

/**
 * 3x3 matrix stored in column-major order.
 */
export declare type Mat3 = [
number,
number,
number,
number,
number,
number,
number,
number,
number,
];

/**
 * 4x4 matrix stored in column-major order.
 */
export declare type Mat4 = [
number,
number,
number,
number,
number,
number,
number,
number,
number,
number,
number,
number,
number,
number,
number,
number,
];

/**
 * A mesh for input and output, suitable for pushing into graphics libraries
 * directly. This may not be manifold since the verts are duplicated
 * along property boundaries that do not match. The additional merge vectors
 * store this missing information, allowing the manifold to be reconstructed.
 *
 * @see {@link https://manifoldcad.org/docs/html/structmanifold_1_1_mesh_g_l_p.html | C++ API: MeshGLP< Precision, I > Struct Template Reference}
 * @group Input & Output
 * @internal
 */
export declare class Mesh {
    constructor(options?: MeshOptions);

    /**
     * Number of properties per vertex, always >= 3.
     */
    numProp: number;

    /**
     * Flat, GL-style interleaved list of all vertex properties: propVal =
     * vertProperties[vert * numProp + propIdx]. The first three properties are
     * always the position x, y, z.
     */
    vertProperties: Float32Array;

    /**
     * The vertex indices of the three triangle corners in CCW (from the outside)
     * order, for each triangle.
     */
    triVerts: Uint32Array;

    /**
     * Optional: A list of only the vertex indicies that need to be merged to
     * reconstruct the manifold.
     */
    mergeFromVert: Uint32Array;

    /**
     * Optional: The same length as mergeFromVert, and the corresponding value
     * contains the vertex to merge with. It will have an identical position, but
     * the other properties may differ.
     */
    mergeToVert: Uint32Array;

    /**
     * Optional: Indicates runs of triangles that correspond to a particular
     * input mesh instance. The runs encompass all of triVerts and are sorted
     * by runOriginalID. Run i begins at triVerts[runIndex[i]] and ends at
     * triVerts[runIndex[i+1]]. All runIndex values are divisible by 3. Returned
     * runIndex will always be 1 longer than runOriginalID, but same length is
     * also allowed as input: triVerts.size() will be automatically appended in
     * this case.
     */
    runIndex: Uint32Array;

    /**
     * Optional: The OriginalID of the mesh this triangle run came from. This ID
     * is ideal for reapplying materials to the output mesh. Multiple runs may
     * have the same ID, e.g. representing different copies of the same input
     * mesh. If you create an input Mesh that you want to be able to reference
     * as one or more originals, be sure to set unique values from reserveIDs().
     */
    runOriginalID: Uint32Array;

    /**
     * Optional: For each run, a 3x4 transform is stored representing how the
     * corresponding original mesh was transformed to create this triangle run.
     * This matrix is stored in column-major order and the length of the overall
     * vector is either 12 * runOriginalID.size() or 0. It is empty in the output
     * of a Manifold that is an original (see originalID()), and every run then
     * has the identity transform.
     */
    runTransform: Float32Array;

    /**
     * Optional: For each run, a bitmask of flags. Bit 0 = backside (this run
     * is on the backside of its original mesh, e.g. from a subtraction).
     * Bit 1 = hasNormals (the first three extra-property channels of this run
     * hold world-frame vertex normals). See `backside(run)` / `hasNormals(run)`.
     */
    runFlags: Uint8Array;

    /**
     * Optional: Length NumTri, contains the source face ID this triangle comes
     * from. Simplification will maintain all edges between triangles with
     * different faceIDs. Input faceIDs will be maintained to the outputs,
     * otherwise this vector will be empty.
     */
    faceID: Uint32Array;

    /**
     * Optional: The X-Y-Z-W weighted tangent vectors for smooth refine(). If
     * non-empty, must be exactly four times as long as Mesh.triVerts. Indexed
     * as 4 * (3 * tri + i) + j, i < 3, j < 4, representing the tangent value
     * Mesh.triVerts[tri][i] along the CCW edge. If empty, mesh is faceted.
     */
    halfedgeTangent: Float32Array;

    /**
     * Number of triangles
     */
    get numTri(): number;

    /**
     * Number of property vertices
     */
    get numVert(): number;

    /**
     * Number of triangle runs. Each triangle run is a set of consecutive
     * triangles that all come from the same instance of the same input mesh.
     */
    get numRun(): number;

    /**
     * Returns a copy with mergeFromVert and mergeToVert vectors updated in order
     * to create a manifold solid. If the Mesh is already manifold, the merge
     * vectors are unchanged. Otherwise, verts along open edges are merged within
     * tolerance (the maximum of the specified tolerance and the baseline
     * bounding-box tolerance), keeping any from the existing merge vectors. The
     * baseline is the bounding box scale times float epsilon, the precision a
     * Manifold made from this mesh gets.
     *
     * There is no guarantee the result will be manifold - this is a best-effort
     * helper function designed primarily to aid in the case where a manifold
     * multi-material Mesh was produced, but its merge vectors were lost due to
     * a round-trip through a file format. Constructing a Manifold from the result
     * throws a ManifoldError if it is not manifold.
     *
     * @param tolerance Default 0, with a bounding-box and precision-based floor.
     */
    merge(tolerance?: number): Mesh;

    /**
     * Gets the three vertex indices of this triangle in CCW order.
     *
     * @param tri triangle index.
     */
    verts(tri: number): SealedUint32Array<3>;

    /**
     * Gets the x, y, z position of this vertex.
     *
     * @param vert vertex index.
     */
    position(vert: number): SealedFloat32Array<3>;

    /**
     * Gets any other properties associated with this vertex.
     *
     * @param vert vertex index.
     */
    extras(vert: number): Float32Array;

    /**
     * Gets the tangent vector starting at verts(tri)[j] pointing to the next
     * Bezier point along the CCW edge. The fourth value is its weight.
     *
     * @param halfedge halfedge index: 3 * tri + j, where j is 0, 1, or 2.
     */
    tangent(halfedge: number): SealedFloat32Array<4>;

    /**
     * Gets the column-major 4x4 matrix transform from the original mesh to these
     * related triangles, or the identity if runTransform does not hold one.
     *
     * @param run triangle run index.
     */
    transform(run: number): Mat4;

    /**
     * Returns true if this triangle run is on the backside compared to the
     * original mesh, e.g. from a subtraction. Informational only - the
     * framework already orients stored normals so the standard `getMesh()`
     * flow returns world-frame values regardless of this bit.
     *
     * @param run triangle run index.
     */
    backside(run: number): boolean;

    /**
     * Returns true if the first three extra-property channels of this run
     * carry world-frame vertex normals (set by `calculateNormals()` or
     * `flagNormals()` and round-tripped via `runFlags` bit 1). Consumers should
     * treat the slot as normals and skip re-applying `runTransform` to it.
     *
     * hasNormals is per-run, so different runs may set it differently.
     * Behavior is undefined when a single propVert is shared by triangles
     * from runs that disagree - the slot has one interpretation, and a
     * transform rotates it for hasNormals=true and clobbers any
     * hasNormals=false sharer. Standard `calculateNormals` and boolean
     * outputs never produce that shape.
     *
     * @param run triangle run index.
     */
    hasNormals(run: number): boolean;
}

/**
 * The double-precision version of Mesh, matching MeshGL64 in C++: the vertex
 * properties, run transforms and tangents are Float64Array. Indices are
 * Uint32Array, as in Mesh. See Mesh for the meaning of each field and method.
 *
 * @see {@link https://manifoldcad.org/docs/html/structmanifold_1_1_mesh_g_l_p.html | C++ API: MeshGLP< Precision, I > Struct Template Reference}
 * @group Input & Output
 * @internal
 */
export declare class Mesh64 {
    constructor(options?: Mesh64Options);

    numProp: number;
    vertProperties: Float64Array;
    triVerts: Uint32Array;
    mergeFromVert: Uint32Array;
    mergeToVert: Uint32Array;
    runIndex: Uint32Array;
    runOriginalID: Uint32Array;
    runTransform: Float64Array;
    runFlags: Uint8Array;
    faceID: Uint32Array;
    halfedgeTangent: Float64Array;

    get numTri(): number;
    get numVert(): number;
    get numRun(): number;

    /**
     * Like Mesh.merge(), in double precision. The baseline is the bounding box
     * scale times 1e-12, the precision a Manifold made from a Mesh64 gets.
     *
     * @param tolerance Default 0, with a bounding-box and precision-based floor.
     */
    merge(tolerance?: number): Mesh64;

    verts(tri: number): SealedUint32Array<3>;

    /** Gets the x, y, z position of this vertex in double precision. */
    position(vert: number): SealedFloat64Array<3>;

    /** Gets any other properties of this vertex in double precision. */
    extras(vert: number): Float64Array;

    /** Like Mesh.tangent(), in double precision. */
    tangent(halfedge: number): SealedFloat64Array<4>;

    transform(run: number): Mat4;
    backside(run: number): boolean;
    hasNormals(run: number): boolean;
}

/**
 * @group Input & Output
 * @internal
 */
export declare interface Mesh64Options {
    numProp: number;
    vertProperties: Float64Array;
    triVerts: Uint32Array;
    mergeFromVert?: Uint32Array;
    mergeToVert?: Uint32Array;
    runIndex?: Uint32Array;
    runOriginalID?: Uint32Array;
    runTransform?: Float64Array;
    runFlags?: Uint8Array;
    faceID?: Uint32Array;
    halfedgeTangent?: Float64Array;
}

/**
 * @group Input & Output
 * @internal
 */
export declare interface MeshOptions {
    numProp: number;
    vertProperties: Float32Array;
    triVerts: Uint32Array;
    mergeFromVert?: Uint32Array;
    mergeToVert?: Uint32Array;
    runIndex?: Uint32Array;
    runOriginalID?: Uint32Array;
    runTransform?: Float32Array;
    runFlags?: Uint8Array;
    faceID?: Uint32Array;
    halfedgeTangent?: Float32Array;
}

/**
 * The finest relative precision a Manifold can have, 1e-12. Pass it to
 * {@link Manifold.withPrecision} to request the finest.
 */
export declare const MIN_RELATIVE_PRECISION: number;

/**
 * Wrap any shape object with this method to display it and any copies as the
 * result, while ghosting out the final result in transparent gray. Helpful for
 * debugging as it allows you to see objects that may be hidden in the interior
 * of the result. Multiple objects marked `only()` will all be shown.
 *
 * A `GLTFNode` is kept along with everything below it, and a `CrossSection`
 * wherever it is displayed.
 *
 * @param target The object to show - returned for chaining.
 */
export declare function only<T extends Manifold | CrossSection | BaseGLTFNode>(target: T): T;

export declare type Polygons = SimplePolygon|SimplePolygon[];

/**
 * One result of {@link Manifold.rayCast} or {@link Manifold.nearestPoint}.
 *
 * @property originalID The originalID of the input mesh the hit triangle came
 * from, as in Mesh.runOriginalID. It is 0 if that mesh was not tracked, e.g. a
 * primitive that never went through asOriginal().
 * @property faceID The faceID the hit triangle got from its input mesh, as in
 * Mesh.faceID. It is 0 if that mesh had no faceID.
 * @property distance For rayCast, the fraction along the segment from 0 to 1.
 * For nearestPoint, the unsigned distance in model units.
 * @property position The hit point.
 * @property normal The geometric face normal at the hit.
 * @property crossing +1 if the ray enters the solid here, -1 if it exits.
 * Summing these along the ray gives the change in winding number from origin
 * to endpoint. Prefer this over the sign of the normal along the ray, which
 * can disagree in degenerate cases. For nearestPoint, +1 outside, -1 inside
 * and 0 on the surface or when there is no hit.
 */
export declare type RayHit = {
    originalID: number,
    faceID: number,
    distance: number,
    position: Vec3,
    normal: Vec3,
    crossing: number
};

/**
 * A two dimensional rectangle, aligned to the coordinate system.
 * @see {@link CrossSection.bounds}
 */
export declare type Rect = {
    min: Vec2,
    max: Vec2
};

/**
 * Clear the list of cached GLTF nodes.
 *
 * This function only works in scripts directly evaluated by the manifoldCAD
 * website or CLI.  When called in an imported library it will have no
 * effect.
 */
export declare function resetGLTFNodes(): void;

/**
 * @inline
 * @hidden
 */
export declare interface SealedFloat32Array<N extends number> extends Float32Array {
    length: N;
}

/**
 * @inline
 * @hidden
 */
export declare interface SealedFloat64Array<N extends number> extends Float64Array {
    length: N;
}

/**
 * @inline
 * @hidden
 */
export declare interface SealedUint32Array<N extends number> extends Uint32Array {
    length: N;
}

/**
 * Returns the number of segments a circle of this radius gets with this
 * quality.
 *
 * @param radius For a given radius of circle, determine how many segments
 * there will be.
 * @param quality The circular quality, see {@link CircularQuality}. Omit it
 * for the defaults.
 */
export declare function segmentsFor(radius: number, quality?: CircularQuality): number;

/**
 * Return a shallow copy of the input manifold with the given material
 * properties applied. They will be carried along through operations.
 * This uses asOriginal(), which keeps the recorded normals of the operands that
 * had them.
 *
 * If all of the manifold already has a material from an earlier
 * `setMaterial()`, the settings not given here are kept, so this stays red:
 *
 * ```js
 * const red = setMaterial(part, {baseColorFactor: [1, 0, 0]});
 * export default setMaterial(red, {roughness: 1});
 * ```
 *
 * Otherwise, such as for an imported model or parts with different
 * materials, the material is replaced.
 *
 * To give a CrossSection a material, put it in a CrossSectionGLTFNode and set
 * its `material`.
 *
 * If `material.attributes` is omitted, a shared registered attribute layout,
 * such as one from `importManifold()`, is kept when it matches all runs and
 * the mesh's property count. An explicit list, including `[]`, takes
 * precedence. In it, an attribute that the manifold already has, such as one
 * from `listAttributes()`, keeps its number of channels. A new attribute
 * whose name starts with an underscore takes one channel:
 *
 * ```js
 * const curved = part.calculateCurvature(-1, part.numProp());
 * export default setMaterial(curved, {
 *   attributes: [...part.listAttributes().map(a => a.name), '_MEAN_CURVATURE'],
 * });
 * ```
 *
 * The list may not give a name twice, and a `TEXCOORD_n` or `COLOR_n` set in
 * it needs every set of its kind numbered below it, as glTF requires.
 *
 * @param manifold The input object.
 * @param material A set of material properties to apply to this manifold.
 */
export declare function setMaterial(manifold: Manifold, material: GLTFMaterial): Manifold;

/**
 * Apply a morphing animation to the input manifold. Specify the end
 * function which will be applied to the vertex positions of the last frame and
 * linearly interpolated across the length of the overall animation. This
 * animation will only be shown if this manifold is used directly on a GLTFNode.
 *
 * @deprecated Set `morphEnd` on the GLTFNode instead, which also works
 * after `setMaterial()` or a transform, and can differ between nodes.
 *
 * @param manifold The object to add morphing animation to.
 * @param func A warping function to apply to the last animation frame.
 */
export declare function setMorphEnd(manifold: Manifold, func: (v: Vec3) => void): void;

/**
 * Apply a morphing animation to the input manifold. Specify the start
 * function which will be applied to the vertex positions of the first frame and
 * linearly interpolated across the length of the overall animation. This
 * animation will only be shown if this manifold is used directly on a GLTFNode.
 *
 * @deprecated Set `morphStart` on the GLTFNode instead, which also works
 * after `setMaterial()` or a transform, and can differ between nodes.
 *
 * @param manifold The object to add morphing animation to.
 * @param func A warping function to apply to the first animation frame.
 */
export declare function setMorphStart(manifold: Manifold, func: (v: Vec3) => void): void;

/**
 * Wrap any shape object with this method to display it and any copies in
 * transparent red. This is particularly useful for debugging `subtract()` as it
 * will allow you find the object even if it doesn't currently intersect the
 * result.
 *
 * A `GLTFNode` is highlighted along with everything below it, and a
 * `CrossSection` wherever it is displayed.
 *
 * @param target The object to show - returned for chaining.
 */
export declare function show<T extends Manifold | CrossSection | BaseGLTFNode>(target: T): T;

export declare type SimplePolygon = Vec2[];

/**
 * Triangulates a set of epsilon-valid polygons.
 *
 * @param polygons The set of polygons, wound CCW and representing multiple
 * polygons and/or holes.
 * @param epsilon The value of epsilon, bounding the uncertainty of the input.
 * @param allowConvex If true (default), the triangulator will use a fast
 * triangulation if the input is convex, falling back to a slower one if not.
 * The triangle quality may be lower, so set to false to disable this
 * optimization.
 * @return The triangles, referencing the original polygon points in order.
 *
 * @see {@link https://manifoldcad.org/docs/html/group___triangulation.html | C++ API: Triangulation}
 */
export declare function triangulate(
polygons: Polygons, epsilon?: number, allowConvex?: boolean): Vec3[];

/**
 * A vector in two dimensional space.
 */
export declare type Vec2 = [number, number];

/**
 * A vector in three dimensional space.
 */
export declare type Vec3 = [number, number, number];

/**
 * Returns the version of the Manifold library.
 *
 * @return Version as [major, minor, patch].
 */
export declare function version(): Vec3;

/**
 * A vertex attribute of a Manifold, as listed by `listAttributes()`.
 *
 * @group Material
 */
export declare interface VertexAttribute {
    /**
     * The glTF attribute name, or `SKIP_1` for a channel that has no name.
     */
    name: GLTFAttribute;
    /**
     * The index of the first channel of this attribute, counted after the
     * position, as in `numProp()`, `setProperties()` and
     * `calculateCurvature()`. In `mesh = manifold.getMesh()`, whose
     * `vertProperties` start each vertex with its x, y, z position, it reads
     * `mesh.vertProperties[vert * mesh.numProp + 3 + channel]`.
     */
    channel: number;
    /**
     * The number of channels this attribute takes.
     */
    width: number;
}

/**
 * Include an imported model for visualization purposes.
 *
 * These nodes contain models that will be exported into the final GLTF
 * document.  They have not been converted into Manifold objects and cannot be
 * modified. They can only be transformed (rotation, scale, translation) or
 * displayed.
 *
 * This is useful for viewing ManifoldCAD models in the context of a larger
 * assembly.
 *
 * GLTF objects meeting the `manifold-gltf` extension will still be manifold
 * when exported.
 *
 * @group Scene Graph
 */
export declare class VisualizationGLTFNode extends BaseGLTFNode {
    /** @internal */
    node?: GLTFTransform.Node;
    /** @internal */
    document?: GLTFTransform.Document;
    /** @internal */
    uri?: string;
    constructor(parent?: BaseGLTFNode);
    clone(newParent?: BaseGLTFNode): VisualizationGLTFNode;
    isEmpty(): boolean;
}

export { }

// Methods that ManifoldCAD adds to manifold-3d classes.
export declare interface Manifold {
    /**
     * List the vertex attributes of this manifold in channel order, after its
     * position. Each entry gives the glTF attribute name, the index of its
     * first channel counted after the position (as in `setProperties()`,
     * while `getMesh().vertProperties` has it 3 channels later), and its
     * number of channels. A channel without a name is listed as `SKIP_1`.
     *
     * ```js
     * const part = await importManifold('part.glb');
     * // [{name: 'NORMAL', channel: 0, width: 3},
     * //  {name: '_TEMPERATURE', channel: 3, width: 1}]
     * part.listAttributes();
     * const temp = part.listAttributes().find(a => a.name === '_TEMPERATURE');
     * const warmer =
     *     part.setProperties(part.numProp(), (newProp, _, oldProp) => {
     *       newProp.splice(0, oldProp.length, ...oldProp);
     *       newProp[temp.channel] += 2;
     *     });
     * ```
     *
     * @group Properties
     */
    listAttributes(): VertexAttribute[];
}
