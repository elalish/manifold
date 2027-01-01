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
import {afterEach, beforeAll, expect, test} from 'vitest';

import {only, show} from './debug.ts';
import type {GLTFMaterial} from './gltf-node.ts';
import {GLTFNode} from './gltf-node.ts';
import {setMaterial} from './material.ts';
import {cleanup, GLTFNodesToGLTFDoc, manifoldToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

let wasm: ManifoldToplevel;
const nativeObjects: Manifold[] = [];

function keep<T extends Manifold>(object: T): T {
  nativeObjects.push(object);
  return object;
}

beforeAll(async () => {
  wasm = await getManifoldModule();
});

afterEach(() => {
  cleanup();
  for (const object of nativeObjects.splice(0)) object.delete();
});

test('exports a material for each material source', async () => {
  const red = keep(
      setMaterial(keep(wasm.Manifold.cube()), {baseColorFactor: [1, 0, 0]}));
  const blue = keep(setMaterial(
      keep(wasm.Manifold.sphere(1).translate([3, 0, 0])),
      {baseColorFactor: [0, 0, 1]}));
  const doc = await manifoldToGLTFDoc(keep(red.add(blue)));
  const colors = doc.getRoot().listMaterials().map(
      material => material.getBaseColorFactor());
  expect(colors).toContainEqual([1, 0, 0, 1]);
  expect(colors).toContainEqual([0, 0, 1, 1]);
});

test.each([['show', show], ['only', only]])(
    'exports both %s sources', async (_, debug) => {
      const cube = keep(debug(keep(wasm.Manifold.cube())));
      const sphere =
          keep(debug(keep(wasm.Manifold.sphere(1).translate([3, 0, 0]))));
      const doc = await manifoldToGLTFDoc(keep(cube.add(sphere)));
      const debugNodes =
          doc.getRoot().listNodes().filter(node => node.getName() === 'debug');
      const vertexCounts = debugNodes.map(
          node =>
              node.getMesh()!.listPrimitives()[0].getAttribute(
                                                     'POSITION')!.getCount());
      expect(new Set(vertexCounts).size).toBe(2);
    });

test.each([
  ['show', show], ['only', only]
])('exports a %s source shared by several nodes', async (_, debug) => {
  const cube = keep(wasm.Manifold.cube());
  const source = keep(debug(keep(wasm.Manifold.sphere(1))));
  const manifold = keep(cube.add(keep(source.translate([0, 2, 0]))));

  const makeNode = (material: GLTFMaterial) => {
    const node = new GLTFNode();
    node.manifold = manifold;
    node.material = material;
    return node;
  };
  const red: GLTFMaterial = {baseColorFactor: [1, 0, 0]};
  const blue: GLTFMaterial = {baseColorFactor: [0, 0, 1]};
  const doc =
      await GLTFNodesToGLTFDoc([makeNode(red), makeNode(red), makeNode(blue)]);

  const debugNodes =
      doc.getRoot().listNodes().filter(node => node.getName() === 'debug');
  expect(debugNodes.length).toBe(3);
  expect(new Set(debugNodes.map(node => node.getParentNode())).size).toBe(3);
  for (const node of debugNodes) {
    expect(node.getMesh()).toBeTruthy();
    expect(node.getTranslation()).toEqual([0, 2, 0]);
  }
});

test('only() debug meshes take the material of their own node', async () => {
  const source = keep(only(keep(wasm.Manifold.cube())));

  const makeNode = (name: string, material: GLTFMaterial) => {
    const node = new GLTFNode();
    node.name = name;
    node.manifold = source;
    node.material = material;
    return node;
  };
  const doc = await GLTFNodesToGLTFDoc([
    makeNode('red', {baseColorFactor: [1, 0, 0]}),
    makeNode('blue', {baseColorFactor: [0, 0, 1]}),
  ]);

  const colors =
      Object.fromEntries(doc.getRoot()
                             .listNodes()
                             .filter(node => node.getName() === 'debug')
                             .map(
                                 node =>
                                     [node.getParentNode()!.getName(),
                                      node.getMesh()!.listPrimitives()[0]
                                          .getMaterial()!.getBaseColorFactor(),
  ]));
  expect(colors).toEqual({red: [1, 0, 0, 1], blue: [0, 0, 1, 1]});
});