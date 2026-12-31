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
 * Assign glTF materials to manifoldCAD models.
 *
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Modelling
 */

import * as GLTFTransform from '@gltf-transform/core';
import {KHRMaterialsUnlit} from '@gltf-transform/extensions';
import {copyToDocument} from '@gltf-transform/functions';
import type {Manifold, ManifoldToplevel} from 'manifold-3d';

import {getPropertyResolver} from './export-model.ts';
import {attributeWidth, checkAttributeSets, checkRepeatedAttributes, isCustomAttribute, isSkipAttribute} from './gltf-io.ts';
import type {AttributeWidths, CustomAttribute} from './gltf-io.ts';
import type {GLTFAttribute, GLTFMaterial} from './gltf-node.ts';
import {BaseGLTFNode, CrossSectionGLTFNode, GLTFNode} from './gltf-node.ts';
import {getDocumentByID} from './import-model.ts';

const defaultMaterial = {
  roughness: 0.2,
  metallic: 1,
  baseColorFactor: [1, 1, 0] as [number, number, number],
  alpha: 1,
  unlit: false,
  doubleSided: false
};

const id2material = new Map<number, GLTFMaterial>();
const materialCache = new Map<GLTFMaterial, GLTFTransform.Material>();

export function cleanup() {
  id2material.clear();
  materialCache.clear();
}

function runIDs(manifold: Manifold): number[] {
  const originalID = manifold.originalID();
  return originalID >= 0 ? [originalID] :
                           [...new Set(manifold.getMesh().runOriginalID)];
}

function sameLayout(a: GLTFMaterial, b: GLTFMaterial): boolean {
  const attributes = a.attributes ?? [];
  const other = b.attributes ?? [];
  return attributes.length === other.length &&
      attributes.every(
          (attribute, i) => attribute === other[i] &&
              a.attributeWidths?.[attribute] ===
                  b.attributeWidths?.[attribute]);
}

function layoutChannels({attributes = [], attributeWidths}: GLTFMaterial):
    number {
  try {
    return attributes.reduce(
        (count, attribute) =>
            count + attributeWidth(attribute, attributeWidths),
        0);
  } catch {
    return Infinity;
  }
}

/**
 * The registered material whose attribute layout all runs share, if it
 * matches the mesh's property count.
 */
function getSharedAttributes(manifold: Manifold): GLTFMaterial|undefined {
  const numProp = manifold.numProp();
  if (numProp === 0) return undefined;

  let shared: GLTFMaterial|undefined;
  for (const id of runIDs(manifold)) {
    const material = id2material.get(id);
    if (!material?.attributes?.length) return undefined;
    if (shared && !sameLayout(material, shared)) return undefined;
    shared = material;
  }

  // setProperties() can change the number of channels without changing run IDs.
  return shared && layoutChannels(shared) === numProp ? shared : undefined;
}

/**
 * A vertex attribute of a Manifold, as listed by `listAttributes()`.
 *
 * @group Material
 */
export interface VertexAttribute {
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

interface Block {
  name: GLTFAttribute;
  start: number;
  width: number;
}

/**
 * List the vertex attributes of a manifold in channel order, after its
 * position. The names come from the materials of its runs, such as those set
 * by `importManifold()` or `setMaterial()`. Every property channel is
 * listed: a channel that no run names, or that runs name differently, is
 * listed as `SKIP_1`. Runs without registered attributes do not affect the
 * result.
 *
 * The names, without `channel` and `width`, can be passed to
 * `setMaterial()` as `attributes` to keep this layout. Every run then has
 * every listed attribute, with the values in its channels: a custom attribute
 * that a primitive of an imported file did not have is zero there.
 *
 * @param manifold The manifold to inspect.
 */
export function listAttributes(manifold: Manifold): VertexAttribute[] {
  const numProp = manifold.numProp();
  if (numProp === 0) return [];

  // For each property channel, the attribute block the runs agree on. null
  // marks a channel they disagree on.
  const blocks = new Array<Block|null|undefined>(numProp);
  for (const id of runIDs(manifold)) {
    const material = id2material.get(id);
    if (!material?.attributes?.length) continue;
    let start = 0;
    for (const name of material.attributes) {
      let width: number;
      try {
        width = attributeWidth(name, material.attributeWidths);
      } catch {
        break;
      }
      // A block cut off by a smaller property count names nothing.
      if (start + width > numProp) break;
      if (!isSkipAttribute(name)) {
        const block = {name, start, width};
        for (let i = start; i < start + width; ++i) {
          const other = blocks[i];
          if (other === undefined) {
            blocks[i] = block;
          } else if (
              other !== null &&
              (other.name !== name || other.start !== start ||
               other.width !== width)) {
            blocks[i] = null;
          }
        }
      }
      start += width;
    }
  }

  const list = Array<VertexAttribute>();
  for (let i = 0; i < numProp;) {
    const block = blocks[i];
    if (block && block.start === i &&
        blocks.slice(i, i + block.width).every(other => other === block)) {
      list.push({name: block.name, channel: i, width: block.width});
      i += block.width;
    } else {
      list.push({name: 'SKIP_1', channel: i, width: 1});
      ++i;
    }
  }
  return list;
}

declare module 'manifold-3d' {
  interface Manifold {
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
}

/**
 * Make `listAttributes()` a method of every Manifold of this module.
 * @internal
 */
export function addAttributeMethods(wasm: ManifoldToplevel) {
  // Factory results use the native prototype, which the public constructor's
  // prototype inherits from. Add the method where getMesh() is defined.
  let owner = wasm.Manifold.prototype;
  while (!Object.hasOwn(owner, 'getMesh')) owner = Object.getPrototypeOf(owner);
  owner.listAttributes = function(this: Manifold) {
    return listAttributes(this);
  };
}

/**
 * The number of channels that the runs of `manifold` give each custom
 * attribute in `attributes`. An application-specific attribute that no run
 * has is left out, so it takes one channel.
 */
function customWidths(
    manifold: Manifold, attributes: GLTFAttribute[]): AttributeWidths {
  const widths: AttributeWidths = {};
  const custom = attributes.filter(isCustomAttribute);
  if (custom.length === 0) return widths;
  for (const id of runIDs(manifold)) {
    const material = id2material.get(id);
    for (const attribute of material?.attributes ?? []) {
      if (!custom.includes(attribute as CustomAttribute)) continue;
      const width = attributeWidth(attribute, material!.attributeWidths);
      if (widths[attribute] !== undefined && widths[attribute] !== width) {
        throw new Error(`Attribute ${attribute} has ${widths[attribute]} and ${
            width} channels in different parts of this manifold.`);
      }
      widths[attribute] = width;
    }
  }
  for (const attribute of custom) {
    if (widths[attribute] === undefined && !attribute.startsWith('_')) {
      throw new Error(
          `${attribute} is not an attribute of this manifold. ` +
          'Only attributes starting with an underscore can be added.');
    }
  }
  return widths;
}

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
export function setMaterial(
    manifold: Manifold, material: GLTFMaterial): Manifold {
  if (typeof (manifold as {asOriginal?: unknown})?.asOriginal !== 'function') {
    throw new TypeError(
        'setMaterial() takes a Manifold. To give a CrossSection a material, ' +
        'put it in a CrossSectionGLTFNode and set its material.');
  }
  const earlier = earlierMaterial(manifold);
  const shared = material.attributes === undefined ?
      getSharedAttributes(manifold) :
      undefined;
  if (material.attributes) checkRepeatedAttributes(material.attributes);
  const widths = shared ? shared.attributeWidths ?? {} :
                          customWidths(manifold, material.attributes ?? []);
  if (material.attributes) checkAttributeSets(material.attributes);
  const out = manifold.asOriginal();
  // Settings not given here are kept from an earlier setMaterial(), but the
  // attribute layout is worked out as if there were none.
  let registered: GLTFMaterial = {...earlier, ...material};
  delete registered.attributeWidths;
  if (material.attributes === undefined) delete registered.attributes;
  if (shared) registered = {...registered, attributes: [...shared.attributes!]};
  if (Object.keys(widths).length > 0) {
    registered = {...registered, attributeWidths: {...widths}};
  }
  fromSetMaterial.add(registered);
  id2material.set(out.originalID(), registered);
  return out;
}

/**
 * Materials registered by setMaterial(), as opposed to imported ones.
 */
const fromSetMaterial = new WeakSet<GLTFMaterial>();

/**
 * The material of an earlier setMaterial(), if all of the manifold has it.
 */
function earlierMaterial(manifold: Manifold): GLTFMaterial|undefined {
  let earlier: GLTFMaterial|undefined;
  for (const id of runIDs(manifold)) {
    const material = id2material.get(id);
    if (!material || !fromSetMaterial.has(material)) return undefined;
    // Compare the settings, as each call stores its own copy, even of the same.
    if (earlier && JSON.stringify(material) !== JSON.stringify(earlier)) {
      return undefined;
    }
    earlier = material;
  }
  return earlier;
}

/**
 * @internal
 */
export const getMaterialByID = (id: number): GLTFMaterial|undefined => {
  return id2material.get(id);
};

/**
 * @internal
 */
export const setMaterialByID = (id: number, material: GLTFMaterial) => {
  id2material.set(id, material);
};

/**
 * Recurse up the scene graph to find a material.
 * @internal
 */
export function getBackupMaterial(node?: BaseGLTFNode): GLTFMaterial {
  if (node != null &&
      (node instanceof GLTFNode || node instanceof CrossSectionGLTFNode)) {
    if (node.material == null) {
      return getBackupMaterial((node.parent as GLTFNode));
    }
    return node.material;
  }
  return {}
}

function copyImportedMaterial(
    doc: GLTFTransform.Document,
    matIn: GLTFMaterial = {}): GLTFTransform.Material|null {
  if (!matIn.sourceMaterial || !matIn.sourceRunID) {
    return null;
  }
  // This is an imported material, attached to an existing document.
  // We need to copy it into place.
  const sourceDoc = getDocumentByID(matIn.sourceRunID!)!;
  const sourceMaterial = matIn.sourceMaterial!;
  const sourceExtensions = sourceDoc.getRoot().listExtensionsUsed();
  const resolve = getPropertyResolver(doc, sourceDoc);
  copyToDocument(doc, sourceDoc, [sourceMaterial], property => {
    // The resolver visits the material's dependencies, including extensions
    // on texture infos. Register each extension before creating its copy.
    if (property instanceof GLTFTransform.ExtensionProperty) {
      const sourceExtension = sourceExtensions.find(
          extension => extension.extensionName === property.extensionName);
      if (sourceExtension) {
        type ExtensionConstructor = new (doc: GLTFTransform.Document) =>
            GLTFTransform.Extension;
        const targetExtension = doc.createExtension(
            sourceExtension.constructor as ExtensionConstructor);
        if (sourceExtension.isRequired()) targetExtension.setRequired(true);
      }
    }
    return resolve(property);
  });
  return resolve(sourceMaterial) as GLTFTransform.Material;
}

/**
 * The base color, with alpha, that a material definition gets in glTF.
 * @internal
 */
export function baseColorOf(matIn: GLTFMaterial = {}):
    [number, number, number, number] {
  const {baseColorFactor, alpha} = {...defaultMaterial, ...matIn};
  return [...baseColorFactor, alpha];
}

function makeDefaultMaterial(
    doc: GLTFTransform.Document,
    matIn: GLTFMaterial = {}): GLTFTransform.Material {
  const {roughness, metallic, baseColorFactor, alpha, unlit, doubleSided} = {
    ...defaultMaterial,
    ...matIn
  };
  const material =
      copyImportedMaterial(doc, matIn) ?? doc.createMaterial(matIn.name ?? '');

  if (unlit) {
    const unlit = doc.createExtension(KHRMaterialsUnlit).createUnlit();
    material.setExtension('KHR_materials_unlit', unlit);
  }

  if (alpha < 1) {
    material.setAlphaMode(GLTFTransform.Material.AlphaMode.BLEND);
  }

  return material.setRoughnessFactor(roughness)
      .setMetallicFactor(metallic)
      .setBaseColorFactor([...baseColorFactor, alpha])
      .setDoubleSided(!!doubleSided || alpha < 1);
}

/**
 *
 * @internal
 */
export function getCachedMaterial(
    doc: GLTFTransform.Document, matDef: GLTFMaterial): GLTFTransform.Material {
  if (!materialCache.has(matDef)) {
    materialCache.set(matDef, makeDefaultMaterial(doc, matDef));
  }
  return materialCache.get(matDef)!;
}
