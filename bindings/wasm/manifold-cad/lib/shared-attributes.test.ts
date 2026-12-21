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

import type {Manifold, ManifoldToplevel} from 'manifold-3d';
import {afterEach, beforeAll, beforeEach, expect, test} from 'vitest';

import type {GLTFMaterial} from './gltf-node.ts';
import {GLTFNode} from './gltf-node.ts';
import {cleanup, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

const plain: GLTFMaterial = {
  baseColorFactor: [1, 1, 1]
};
const colored: GLTFMaterial = {
  attributes: ['COLOR_0']
};
const red: GLTFMaterial = {
  baseColorFactor: [1, 0, 0]
};

let wasm: ManifoldToplevel;
let cube: Manifold;

beforeAll(async () => {
  wasm = await getManifoldModule();
});

beforeEach(() => {
  const base = wasm.Manifold.cube();
  cube = base.setProperties(3, (color, position) => {
    for (let i = 0; i < 3; i++) color[i] = position[i];
  });
  base.delete();
});

afterEach(() => {
  cleanup();
  cube.delete();
});

async function exportNodes(materials: Record<string, GLTFMaterial>) {
  const nodes = Object.entries(materials).map(([name, material]) => {
    const node = new GLTFNode();
    node.name = name;
    node.manifold = cube;
    node.material = material;
    return node;
  });
  const doc = await GLTFNodesToGLTFDoc(nodes);
  const meshNodes = doc.getRoot().listNodes().filter(node => node.getMesh());
  return Object.fromEntries(meshNodes.map(node => {
    const [primitive] = node.getMesh()!.listPrimitives();
    return [
      node.getName(), {
        semantics: primitive.listSemantics().sort(),
        position: primitive.getAttribute('POSITION'),
        color: primitive.getMaterial()!.getBaseColorFactor()
      }
    ];
  }));
}

test.each([
  ['first', {colored, plain}],
  ['last', {plain, colored}],
])('A shared Manifold keeps vertex colors on the %s node', async (_, nodes) => {
  const result = await exportNodes(nodes);
  expect(result.colored.semantics).toEqual(['COLOR_0', 'POSITION']);
  expect(result.plain.semantics).toEqual(['POSITION']);
});

test('Nodes with the same attributes still share their vertices', async () => {
  const result = await exportNodes({colored, plain, red});
  expect(result.red.position).toBe(result.plain.position);
  expect(result.red.color).toEqual([1, 0, 0, 1]);
  expect(result.plain.color).toEqual([1, 1, 1, 1]);
});
