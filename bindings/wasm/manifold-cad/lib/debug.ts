// Copyright 2022-2025 The Manifold Authors.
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
 * Use material properties (like transparency and colour) to debug manifoldCAD
 * models.
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Modelling
 */

import {Document, Mesh as GLTFMesh, Node, Primitive} from '@gltf-transform/core';
import type {CrossSection, Manifold, Mesh} from 'manifold-3d';

import type {Properties} from './gltf-io.ts';
import {debugMeshes, writeMesh} from './gltf-io.ts';
import {BaseGLTFNode, type GLTFMaterial} from './gltf-node.ts';
import {getCachedMaterial, getMaterialByID as getOriginalMaterialByID} from './material.ts';

// Debug setup to show source meshes
let ghost = false;
const shown = new Map<number, Mesh>();
const singles = new Map<number, Mesh>();
// Nodes and CrossSections flagged with `show()` or `only()`.
const shownObjects = new Set<BaseGLTFNode|CrossSection>();
const singleObjects = new Set<BaseGLTFNode|CrossSection>();

const SHOW = {
  baseColorFactor: [1, 0, 0],
  alpha: 0.25,
  roughness: 1,
  metallic: 0
} as GLTFMaterial;

const GHOST = {
  baseColorFactor: [0.5, 0.5, 0.5],
  alpha: 0.25,
  roughness: 1,
  metallic: 0
} as GLTFMaterial;

export function cleanup() {
  ghost = false;
  shown.clear();
  singles.clear();
  shownObjects.clear();
  singleObjects.clear();
  highlighted = false;
}

const getDebugMeshByID = (id: number):
    Mesh|undefined => {
      return shown.has(id) ? shown.get(id) : singles.get(id);
    }

/**
 * Material for a debug visualization.
 *
 * There are two conditions:
 *
 *   * This is a mesh that has been flagged with `show`.
 *     It will be highlighted with the SHOW material.
 *   * This is a mesh that has been flagged with `only`.
 *     Any other mesh will have the GHOST material, while
 *     this one gets it's natural material.
 *
 * @param id The `originalID` of the mesh.
 */
const getDebugMaterialByID = (id: number):
    GLTFMaterial|undefined => {
      const show = shown.has(id);
      const inMesh = show ? shown.get(id) : singles.get(id);
      if (show && inMesh) {
        return SHOW;
      }

      return getOriginalMaterialByID(id);
    }

/**
 * Override materials when debugging.
 *
 * When a mesh is flagged with `only`, we set the `ghost` global.
 * Everything gets rendered in the GHOST material, while the flagged
 * mesh is added as a debug node.
 *
 * @param id The `originalID` of the mesh.
 */
export const getMaterialByID = (id: number): GLTFMaterial|undefined =>
    ghost ? GHOST : getOriginalMaterialByID(id);

/**
 * The materials that `only()` replaced with the ghost material, by primitive,
 * so exports for printing can keep the real colors.  Tracked here rather than
 * in the glTF, so the GLB is unchanged.
 * @internal
 */
export const realMaterials = new WeakMap<Primitive, GLTFMaterial>();

/**
 * Whether `only()` is ghosting the model.
 * @internal
 */
export const isGhosting = () => ghost;

/**
 * While `only()` ghosts the model, record the real material of each run's
 * primitive.
 * @internal
 */
export function recordRealMaterials(
    mesh: GLTFMesh, manifoldMesh: Mesh, backupMaterial: GLTFMaterial) {
  if (!ghost) return;
  mesh.listPrimitives().forEach((primitive, run) => {
    const id = manifoldMesh.runOriginalID![run];
    realMaterials.set(primitive, getOriginalMaterialByID(id) || backupMaterial);
  });
}

const debug = (manifold: Manifold, map: Map<number, Mesh>) => {
  let result = manifold.asOriginal();
  map.set(result.originalID(), result.getMesh());
  return result;
};

const flag = <T extends Manifold|CrossSection|BaseGLTFNode>(
    target: T, name: string, map: Map<number, Mesh>,
    objects: Set<BaseGLTFNode|CrossSection>): T => {
  if (target instanceof BaseGLTFNode) {
    objects.add(target);
    return target;
  }
  const object = target as {asOriginal?: unknown, toPolygons?: unknown};
  if (typeof object?.asOriginal === 'function') {
    return debug(target as Manifold, map) as T;
  }
  if (typeof object?.toPolygons === 'function') {
    objects.add(target as CrossSection);
    return target;
  }
  throw new TypeError(
      `${name}() needs a Manifold, CrossSection or GLTFNode, not ${
          target === null ? 'null' : typeof target}.`);
};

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
export function show<T extends Manifold|CrossSection|BaseGLTFNode>(target: T):
    T {
  return flag(target, 'show', shown, shownObjects);
};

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
export function only<T extends Manifold|CrossSection|BaseGLTFNode>(target: T):
    T {
  ghost = true;
  return flag(target, 'only', singles, singleObjects);
};

const flaggedIn =
    (objects: Set<BaseGLTFNode|CrossSection>, node: BaseGLTFNode) => {
      const crossSection = (node as {crossSection?: CrossSection}).crossSection;
      if (crossSection && objects.has(crossSection)) return true;
      for (let n: BaseGLTFNode|undefined = node; n; n = n.parent) {
        if (objects.has(n)) return true;
      }
      return false;
    };

/**
 * Whether `show()` was called on this node, an ancestor, or its CrossSection.
 * @internal
 */
export const isNodeShown = (node: BaseGLTFNode) =>
    flaggedIn(shownObjects, node);

/**
 * Whether `only()` was called on this node, an ancestor, or its CrossSection.
 * @internal
 */
export const isNodeSingled = (node: BaseGLTFNode) =>
    flaggedIn(singleObjects, node);

// Whether any node was highlighted in this export.
let highlighted = false;

/**
 * Whether `show()` or `only()` changed any materials in this export, so meshes
 * that look alike must not be merged: they may print in different colors.
 * @internal
 */
export const isHighlighting = () => ghost || highlighted;

const SHOW_DOUBLE_SIDED = {
  ...SHOW,
  doubleSided: true
} as GLTFMaterial;
const GHOST_DOUBLE_SIDED = {
  ...GHOST,
  doubleSided: true
} as GLTFMaterial;

// The material a primitive prints with, for exports that ignore debugging.
const printMaterial = (primitive: Primitive): GLTFMaterial|undefined => {
  const real = realMaterials.get(primitive);
  if (real) return real;
  const material = primitive.getMaterial();
  if (!material) return undefined;
  const [r, g, b, alpha] = material.getBaseColorFactor();
  return {baseColorFactor: [r, g, b], alpha, name: material.getName()};
};

/**
 * Give a node flagged with `show()` or `only()`, and any glTF nodes under it
 * such as an imported model, debug materials: red for `show()`, and the real
 * ones for `only()`, which ghosts everything else, CrossSections and imported
 * models included.
 *
 * Each mesh is replaced by a copy that shares its geometry, so other nodes
 * using it are unchanged.  The copy records the materials it prints with, so
 * 3MF exports keep the real colors.
 *
 * @internal
 */
export function highlightNode(
    doc: Document, node: Node, nodeDef: BaseGLTFNode) {
  const shown = isNodeShown(nodeDef);
  // Under only(), everything else is ghosted: Manifolds already are, so this
  // ghosts CrossSections and imported models too.
  const ghosted = ghost && !shown && !isNodeSingled(nodeDef);
  if (!ghost && !shown) return;

  node.traverse(target => {
    const mesh = target.getMesh();
    if (!mesh || debugMeshes.has(mesh)) return;

    const copy =
        doc.createMesh(mesh.getName()).setWeights(mesh.getWeights()).setExtras({
          clonedFrom: mesh.getExtras().clonedFrom ?? mesh
        });
    let changed = false;
    for (const primitive of mesh.listPrimitives()) {
      const clone = primitive.clone();
      const print = printMaterial(primitive);
      const doubleSided = primitive.getMaterial()?.getDoubleSided();
      if (shown) {
        clone.setMaterial(
            getCachedMaterial(doc, doubleSided ? SHOW_DOUBLE_SIDED : SHOW));
        changed = true;
      } else if (ghosted && !realMaterials.has(primitive)) {
        clone.setMaterial(
            getCachedMaterial(doc, doubleSided ? GHOST_DOUBLE_SIDED : GHOST));
        changed = true;
      } else if (!ghosted && realMaterials.has(primitive)) {
        clone.setMaterial(getCachedMaterial(doc, print!));
        changed = true;
      }
      if (print) realMaterials.set(clone, print);
      copy.addPrimitive(clone);
    }
    if (changed) {
      target.setMesh(copy);
      highlighted = true;
    } else {
      copy.listPrimitives().forEach(primitive => primitive.dispose());
      copy.dispose();
    }
  });
}

/**
 *
 * @internal
 */
export const getDebugGLTFMesh =
    (doc: Document, manifoldMesh: Mesh, id2properties: Map<number, Properties>,
     backupMaterial: GLTFMaterial = {}) => {
      const debugNodes = [];

      for (const [run, id] of manifoldMesh.runOriginalID!.entries()) {
        const debugMesh = getDebugMeshByID(id);
        if (!debugMesh) {
          continue;
        }

        // Here, we'll get back either a debug material (like SHOW),
        // or the original mesh material.
        const material = getDebugMaterialByID(id) || backupMaterial;
        id2properties.get(id)!.material = getCachedMaterial(doc, material);

        const mesh = writeMesh(doc, debugMesh, id2properties);
        debugMeshes.add(mesh);
        const debugNode = doc.createNode('debug').setMesh(mesh).setMatrix(
            manifoldMesh.transform(run));
        debugNodes.push(debugNode);
      }
      return debugNodes;
    };
