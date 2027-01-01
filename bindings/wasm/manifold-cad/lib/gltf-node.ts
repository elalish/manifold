// Copyright 2025 The Manifold Authors.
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

/**
 * Nodes enable ManifoldCAD users to build models that are beyond a single
 * Manifold object. This can range from assembling models to animation to even
 * including non-manifold objects from other sources.
 *
 * ManifoldCAD uses the `GLTFNode` class to manage objects that will be exported
 * into a gltf-transform document.
 *
 * It's important to note that gltf-transform *also* has a `Node` class,
 * representing objects that are *already* part of a gltf-transform document.
 * That class can mostly be seen in import and export related code.
 *
 * This leads to the confusing case where, `VisualizationGLTFNode` is both.  It
 * is a manifoldCAD node that contains an imported gltf-transform `Node`.  It
 * specifies how that gltf-transform node will be scaled, rotated and translated
 * when it is eventually copied into a new gltf-transform document at export
 * time.
 *
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Core
 */

import type * as GLTFTransform from '@gltf-transform/core';
import type {CrossSection, Manifold, Vec3} from 'manifold-3d';

import {getManifoldModuleSync} from './wasm.ts';

const nodes = new Array<BaseGLTFNode>();
const childrenByParent = new WeakMap<BaseGLTFNode, BaseGLTFNode[]>();


/**
 * @inline
 * @internal
 */
export type GLTFAttribute = 'POSITION'|'NORMAL'|'TANGENT'|'TEXCOORD_0'|
    'TEXCOORD_1'|'COLOR_0'|'JOINTS_0'|'WEIGHTS_0'|'SKIP_1'|'SKIP_2'|'SKIP_3'|
    'SKIP_4'|`TEXCOORD_${number}`|`COLOR_${number}`|`_${string}`;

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
export interface GLTFMaterial {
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
 * The abstract class from which other classes inherit.  Common methods and
 * properties live here.
 * @group Scene Graph
 */
export abstract class BaseGLTFNode {
  /** @internal */
  readonly #parent?: BaseGLTFNode;
  name?: string;

  // Internally, gltf-transform stores transformations as separate translation,
  // rotation and scale vectors.  It can convert those vectors to and from a
  // transformation matrix as needed.
  translation?: Vec3|((t: number) => Vec3);

  /**
   * From the reference frame of the model being rotated, rotations are applied
   * in *z-y'-x"* order. That is yaw first, then pitch and finally roll.
   *
   * From the global reference frame, a model will be rotated in *x-y-z* order.
   * That is about the global X axis, then global Y axis, and finally global Z.
   *
   * This matches the behaviour of `Manifold.rotate()`.
   */
  rotation?: Vec3|((t: number) => Vec3);
  scale?: Vec3|((t: number) => Vec3);

  /**
   * Operations added by `translate()` and `rotate()`, in order.
   * Replaced rather than changed, so clones never share additions.
   * @internal
   */
  transforms: ReadonlyArray<
      {type: 'translate' | 'rotate', value: Vec3|((t: number) => Vec3)}> = [];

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
  translate(translation: Vec3|((t: number) => Vec3)): this {
    return this.#addTransform('translate', translation);
  }

  /**
   * Rotate this node about the origin of its parent, after its `scale`,
   * `rotation`, `translation` and any earlier `translate()` or `rotate()`
   * calls.  Angles are in degrees, applied like the `rotation` property.
   *
   * Pass a function of time to animate the rotation.  See `translate()`.
   *
   * @param rotation [X, Y, Z] degrees, or a function from time to [X, Y, Z].
   */
  rotate(rotation: Vec3|((t: number) => Vec3)): this {
    return this.#addTransform('rotate', rotation);
  }

  #addTransform(type: 'translate'|'rotate', value: unknown): this {
    const isVec3 = Array.isArray(value) && value.length === 3 &&
        value.every(v => typeof v === 'number' && Number.isFinite(v));
    if (typeof value !== 'function' && !isVec3) {
      const nodeName = this.name ? ` "${this.name}"` : '';
      throw new TypeError(`Invalid GLTFNode${nodeName}.${
          type}(): expected a 3-element array of finite numbers or a function of time.`);
    }
    const copy =
        (typeof value === 'function' ? value : [...value as Vec3]) as Vec3 |
        ((t: number) => Vec3);
    this.transforms = [...this.transforms, {type, value: copy}];
    return this;
  }

  constructor(parent?: BaseGLTFNode) {
    this.#parent = parent;
    if (parent) {
      const children = childrenByParent.get(parent);
      if (children) {
        children.push(this);
      } else {
        childrenByParent.set(parent, [this]);
      }
    }
  }

  get parent() {
    return this.#parent;
  }

  /**
   * Does this node have any geometry that needs to be converted on export?
   * @internal
   */
  isEmpty(): boolean {
    return true;
  }
}

/**
 * Position a manifold model for later export.
 * @group Scene Graph
 */
export class GLTFNode extends BaseGLTFNode {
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

  clone(newParent?: BaseGLTFNode) {
    const copy = new GLTFNode(newParent ?? this.parent);
    Object.assign(copy, this);
    return copy;
  }

  isEmpty() {
    return this.manifold?.isEmpty() ?? true;
  }
}

/**
 * Track created GLTFNodes for top level scripts.
 *
 */
export class GLTFNodeTracked extends GLTFNode {
  constructor(parent?: BaseGLTFNode) {
    super(parent);
    nodes.push(this);
  }

  clone(newParent?: BaseGLTFNode) {
    const copy = new GLTFNodeTracked(newParent ?? this.parent);
    Object.assign(copy, this);
    return copy;
  }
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
export class VisualizationGLTFNode extends BaseGLTFNode {
  /** @internal */
  node?: GLTFTransform.Node;
  /** @internal */
  document?: GLTFTransform.Document;
  /** @internal */
  uri?: string;

  constructor(parent?: BaseGLTFNode) {
    super(parent);
  }

  clone(newParent?: BaseGLTFNode) {
    const copy = new VisualizationGLTFNode(newParent ?? this.parent);
    Object.assign(copy, this);
    return copy;
  }

  isEmpty() {
    return !this.document;
  }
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
export class CrossSectionGLTFNode extends BaseGLTFNode {
  crossSection?: CrossSection;
  material?: GLTFMaterial;

  private _runid?: number;

  constructor(parent?: BaseGLTFNode) {
    super(parent);
  }

  clone(newParent?: BaseGLTFNode) {
    const copy = new CrossSectionGLTFNode(newParent ?? this.parent);
    Object.assign(copy, this);
    return copy;
  }

  isEmpty() {
    return this.crossSection?.isEmpty() ?? true;
  }

  /**
   * Get the runID for this node.
   * If there is no runID set, lazily assign one.
   *
   * We don't need these for regular operations, but they do help when
   * converting to meshes for export.
   * @internal
   */
  get runID(): number {
    if (this._runid === undefined) {
      this._runid = getManifoldModuleSync()!.Manifold.reserveIDs(1);
    }
    return this._runid;
  }
}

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
export function getGLTFNodes() {
  return nodes;
};

/**
 * Clear the list of cached GLTF nodes.
 *
 * This function only works in scripts directly evaluated by the manifoldCAD
 * website or CLI.  When called in an imported library it will have no
 * effect.
 */
export function resetGLTFNodes() {
  nodes.length = 0;
};

/**
 * @internal
 */
export const cleanup = () => {
  resetGLTFNodes();
};

/**
 * Select GLTFNodes for the supplied models, including their descendants.
 *
 * @param any An object or array of models.
 * @returns An array of GLTFNodes.
 */
export async function anyToGLTFNodeList(
    any: Manifold|BaseGLTFNode|CrossSection|
    Array<Manifold|BaseGLTFNode|CrossSection>): Promise<Array<BaseGLTFNode>> {
  const selected = new Set<BaseGLTFNode>();
  const add = (model: typeof any) => {
    if (Array.isArray(model)) {
      model.forEach(add);
    } else if (model instanceof BaseGLTFNode) {
      selected.add(model);
    } else if (model.constructor.name === 'Manifold') {
      const node = new GLTFNode();
      node.manifold = model as Manifold;
      selected.add(node);
    } else if (model.constructor.name === 'CrossSection') {
      const node = new CrossSectionGLTFNode();
      node.crossSection = model as CrossSection;
      selected.add(node);
    } else {
      throw new Error('Cannot convert model to GLTFNode!');
    }
  };
  add(any);

  // Set iteration also visits the newly appended descendants. This retains
  // the explicit selection's order and visits overlapping subtrees only once.
  for (const node of selected) {
    for (const child of childrenByParent.get(node) ?? []) {
      selected.add(child);
    }
  }
  return [...selected];
}
