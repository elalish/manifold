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
import type {Manifold} from 'manifold-3d';

import {getPropertyResolver} from './export-model.ts';
import {attributeDefs} from './gltf-io.ts';
import type {GLTFMaterial} from './gltf-node.ts';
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

function getSharedAttributes(manifold: Manifold): GLTFMaterial['attributes'] {
  const numProp = manifold.numProp();
  if (numProp === 0) return undefined;

  const originalID = manifold.originalID();
  const runIDs =
      originalID >= 0 ? [originalID] : manifold.getMesh().runOriginalID ?? [];
  let shared: GLTFMaterial['attributes'];
  for (const id of runIDs) {
    const attributes = id2material.get(id)?.attributes;
    if (!attributes?.length) return undefined;
    if (shared &&
        (attributes.length !== shared.length ||
         attributes.some((attribute, i) => attribute !== shared![i]))) {
      return undefined;
    }
    shared = attributes;
  }

  // setProperties() can change the number of channels without changing run IDs.
  const channels = shared?.reduce(
      (count, attribute) =>
          count + (attributeDefs[attribute]?.components ?? Infinity),
      0);
  return channels === numProp ? shared : undefined;
}

/**
 * Return a shallow copy of the input manifold with the given material
 * properties applied. They will be carried along through operations.
 * This uses asOriginal(), which keeps the recorded normals of the operands that
 * had them.
 *
 * If `material.attributes` is omitted, a shared registered attribute layout,
 * such as one from `importManifold()`, is kept when it matches all runs and
 * the mesh's property count. An explicit list, including `[]`, takes
 * precedence.
 *
 * @param manifold The input object.
 * @param material A set of material properties to apply to this manifold.
 */
export function setMaterial(
    manifold: Manifold, material: GLTFMaterial): Manifold {
  const attributes = material.attributes === undefined ?
      getSharedAttributes(manifold) :
      undefined;
  const out = manifold.asOriginal();
  id2material.set(
      out.originalID(),
      attributes ? {...material, attributes: [...attributes]} : material);
  return out;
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
