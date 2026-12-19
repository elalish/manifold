// Copyright 2026 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import type {CrossSection, ManifoldToplevel} from 'manifold-3d';
import {afterEach, beforeAll, beforeEach, expect, test} from 'vitest';

import type {BaseGLTFNode, GLTFMaterial} from './gltf-node.ts';
import {CrossSectionGLTFNode, GLTFNode} from './gltf-node.ts';
import {cleanup, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

const red: GLTFMaterial = {
  baseColorFactor: [1, 0, 0]
};
const blue: GLTFMaterial = {
  baseColorFactor: [0, 0, 1]
};

let wasm: ManifoldToplevel;
let square: CrossSection;

beforeAll(async () => {
  wasm = await getManifoldModule();
});

beforeEach(() => {
  square = wasm.CrossSection.square(1);
});

afterEach(() => {
  cleanup();
  square.delete();
});

function makeNode(name: string, material?: GLTFMaterial, parent?: GLTFNode) {
  const node = new CrossSectionGLTFNode(parent);
  node.name = name;
  node.crossSection = square;
  node.material = material;
  return node;
}

async function exportMaterials(nodes: BaseGLTFNode[]) {
  const doc = await GLTFNodesToGLTFDoc(nodes);
  const name2material = new Map();
  for (const node of doc.getRoot().listNodes()) {
    const material = node.getMesh()?.listPrimitives()[0].getMaterial();
    if (material) name2material.set(node.getName(), material);
  }
  return name2material;
}

test('Nodes sharing a CrossSection keep their own materials', async () => {
  const materials =
      await exportMaterials([makeNode('red', red), makeNode('blue', blue)]);
  expect(materials.get('red').getBaseColorFactor()).toEqual([1, 0, 0, 1]);
  expect(materials.get('blue').getBaseColorFactor()).toEqual([0, 0, 1, 1]);
  expect(materials.get('red').getDoubleSided()).toBe(true);
  expect(materials.get('blue').getDoubleSided()).toBe(true);
});

test('A shared CrossSection without a material is magenta', async () => {
  const materials =
      await exportMaterials([makeNode('red', red), makeNode('default')]);
  expect(materials.get('red').getBaseColorFactor()).toEqual([1, 0, 0, 1]);
  expect(materials.get('default').getBaseColorFactor()).toEqual([1, 0, 1, 1]);
});

test('A CrossSection inherits the material of its parent', async () => {
  const parent = new GLTFNode();
  parent.material = red;
  const materials = await exportMaterials(
      [parent, makeNode('child', undefined, parent), makeNode('own', red)]);
  expect(materials.get('child').getBaseColorFactor()).toEqual([1, 0, 0, 1]);
  expect(materials.get('own').getBaseColorFactor()).toEqual([1, 0, 0, 1]);
});
