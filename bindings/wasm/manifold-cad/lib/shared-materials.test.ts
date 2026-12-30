// Copyright 2026 The Manifold Authors.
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

import type {Manifold, ManifoldToplevel} from 'manifold-3d';
import {afterEach, beforeAll, beforeEach, expect, test} from 'vitest';

import {only, realMaterials} from './debug.ts';
import type {GLTFMaterial} from './gltf-node.ts';
import {GLTFNode} from './gltf-node.ts';
import {baseColorOf, setMaterial} from './material.ts';
import {cleanup, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

const red: GLTFMaterial = {
  baseColorFactor: [1, 0, 0]
};
const blue: GLTFMaterial = {
  baseColorFactor: [0, 0, 1]
};
const RED = [1, 0, 0, 1];
const BLUE = [0, 0, 1, 1];

let wasm: ManifoldToplevel;
const models: Manifold[] = [];
// A red cube, and a sphere that takes the material of its node.
let part: Manifold;

function keep(model: Manifold): Manifold {
  models.push(model);
  return model;
}

beforeAll(async () => {
  wasm = await getManifoldModule();
});

beforeEach(() => {
  const cube = keep(setMaterial(keep(wasm.Manifold.cube()), red));
  const sphere = keep(keep(wasm.Manifold.sphere(1)).translate([3, 0, 0]));
  part = keep(cube.add(sphere));
});

afterEach(() => {
  cleanup();
  for (const model of models.splice(0)) model.delete();
});

function makeNode(name: string, material: GLTFMaterial, manifold = part) {
  const node = new GLTFNode();
  node.name = name;
  node.manifold = manifold;
  node.material = material;
  return node;
}

/** The base colors of each node's cube and sphere, in sorted order. */
async function exportColors(nodes: GLTFNode[]) {
  const doc = await GLTFNodesToGLTFDoc(nodes);
  return Object.fromEntries(nodes.map(({name}) => {
    const node = doc.getRoot().listNodes().find(n => n.getName() === name)!;
    return [
      name,
      node.getMesh()!.listPrimitives()
          .map(primitive => {
            const real = realMaterials.get(primitive);
            return real ? baseColorOf(real) :
                          primitive.getMaterial()!.getBaseColorFactor();
          })
          .sort()
    ];
  }));
}

test.each([
  ['first', ['red', 'blue']],
  ['last', ['blue', 'red']],
])('setMaterial() wins when its material is also on the %s node',
   async (_, order) => {
     const materials: Record<string, GLTFMaterial> = {red, blue};
     const colors =
         await exportColors(order.map(name => makeNode(name, materials[name])));
     expect(colors.red).toEqual([RED, RED]);
     expect(colors.blue).toEqual([BLUE, RED]);
   });

test('only() records the same materials for printing', async () => {
  const other = keep(only(keep(wasm.Manifold.cube())));
  const colors = await exportColors(
      [makeNode('red', red), makeNode('blue', blue), makeNode('x', {}, other)]);
  expect(colors.red).toEqual([RED, RED]);
  expect(colors.blue).toEqual([BLUE, RED]);
});
