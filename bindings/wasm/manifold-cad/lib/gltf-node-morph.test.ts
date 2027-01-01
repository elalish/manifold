// Copyright 2027 The Manifold Authors.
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

import type {Document} from '@gltf-transform/core';
import type {Manifold, ManifoldToplevel, Vec3} from 'manifold-3d';
import {afterEach, beforeAll, expect, test} from 'vitest';

import {setMorphEnd} from './animation.ts';
import {fromArrayBuffer, toArrayBuffer} from './gltf-io.ts';
import {cleanup as cleanupNodes, GLTFNode} from './gltf-node.ts';
import {setMaterial} from './material.ts';
import {cleanup, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

let wasm: ManifoldToplevel;
const objects: Manifold[] = [];
beforeAll(async () => {
  wasm = await getManifoldModule();
});
afterEach(() => {
  cleanup();
  cleanupNodes();
  for (const object of objects.splice(0)) object.delete();
});

const keep = (m: Manifold) => (objects.push(m), m);
const stretch = (v: Vec3) => {
  v[2] *= 2;
};
const widen = (v: Vec3) => {
  v[0] *= 3;
};

function node(manifold: Manifold, props: Partial<GLTFNode> = {}) {
  const n = new GLTFNode();
  n.manifold = manifold;
  return Object.assign(n, props);
}

async function exportNodes(nodes: GLTFNode[]) {
  return fromArrayBuffer(await toArrayBuffer(await GLTFNodesToGLTFDoc(nodes)));
}

const weightChannels = (doc: Document) =>
    doc.getRoot().listAnimations().flatMap(
        a => a.listChannels().filter(c => c.getTargetPath() === 'weights'));

// Largest morph delta along each axis, for the node's mesh.
function maxDelta(doc: Document, index: number) {
  const mesh =
      doc.getRoot().listNodes().filter(n => n.getMesh())[index].getMesh()!;
  const max = [0, 0, 0];
  for (const primitive of mesh.listPrimitives()) {
    const target = primitive.listTargets()[0]?.getAttribute('POSITION');
    if (!target) continue;
    const a = target.getArray()!;
    for (let i = 0; i < a.length; ++i)
      max[i % 3] = Math.max(max[i % 3], Math.abs(a[i]));
  }
  return max;
}

test('morphEnd on the node animates it', async () => {
  const doc = await exportNodes(
      [node(keep(wasm.Manifold.sphere(5, 16)), {morphEnd: stretch})]);
  expect(weightChannels(doc)).toHaveLength(1);
  expect(maxDelta(doc, 0)[2]).toBeCloseTo(5, 3);
});

test('the morph survives setMaterial(), unlike setMorphEnd()', async () => {
  const sphere = keep(wasm.Manifold.sphere(5, 16));
  const red = keep(setMaterial(sphere, {baseColorFactor: [1, 0, 0]}));
  const doc = await exportNodes([node(red, {morphEnd: stretch})]);
  expect(weightChannels(doc)).toHaveLength(1);
  expect(maxDelta(doc, 0)[2]).toBeCloseTo(5, 3);
});

test('the morph works on a transformed Manifold', async () => {
  const moved = keep(wasm.Manifold.sphere(5, 16).translate([0, 0, 10]));
  const doc = await exportNodes([node(moved, {morphEnd: stretch})]);
  // The morph sees the translated positions, so the top moves by 15.
  expect(maxDelta(doc, 0)[2]).toBeCloseTo(15, 3);
});

test('nodes sharing a Manifold can have different morphs', async () => {
  const sphere = keep(wasm.Manifold.sphere(5, 16));
  const doc = await exportNodes([
    node(sphere, {morphEnd: stretch}), node(sphere, {morphEnd: widen}),
    node(sphere)
  ]);
  expect(weightChannels(doc)).toHaveLength(2);
  const [a, b, c] = [0, 1, 2].map(i => maxDelta(doc, i));
  expect(a[2]).toBeCloseTo(5, 3);
  expect(a[0]).toBeCloseTo(0, 3);
  expect(b[0]).toBeCloseTo(10, 3);
  expect(b[2]).toBeCloseTo(0, 3);
  expect(c).toEqual([0, 0, 0]);
  expect(doc.getRoot().listMeshes()).toHaveLength(3);
});

test('nodes sharing a Manifold and a morph share one mesh', async () => {
  const sphere = keep(wasm.Manifold.sphere(5, 16));
  const doc = await exportNodes(
      [node(sphere, {morphEnd: stretch}), node(sphere, {morphEnd: stretch})]);
  expect(weightChannels(doc)).toHaveLength(2);
  expect(doc.getRoot().listMeshes()).toHaveLength(1);
});

test('the same animated Manifold in two colors', async () => {
  const sphere = keep(wasm.Manifold.sphere(5, 16));
  const doc = await exportNodes([
    node(sphere, {morphEnd: stretch, material: {baseColorFactor: [1, 0, 0]}}),
    node(sphere, {morphEnd: stretch, material: {baseColorFactor: [0, 0, 1]}})
  ]);
  expect(weightChannels(doc)).toHaveLength(2);
  expect(maxDelta(doc, 0)[2]).toBeCloseTo(5, 3);
  expect(maxDelta(doc, 1)[2]).toBeCloseTo(5, 3);
});

test('setMorphEnd() still works, and the node\'s morph wins', async () => {
  const sphere = keep(wasm.Manifold.sphere(5, 16));
  setMorphEnd(sphere, stretch);
  const doc =
      await exportNodes([node(sphere), node(sphere, {morphEnd: widen})]);
  expect(weightChannels(doc)).toHaveLength(2);
  expect(maxDelta(doc, 0)[2]).toBeCloseTo(5, 3);
  expect(maxDelta(doc, 1)[0]).toBeCloseTo(10, 3);
  expect(maxDelta(doc, 1)[2]).toBeCloseTo(0, 3);
});

test('children don\'t inherit the morph', async () => {
  const parent = node(keep(wasm.Manifold.sphere(5, 16)), {morphEnd: stretch});
  const child = new GLTFNode(parent);
  child.manifold = keep(wasm.Manifold.cube(2));
  const doc = await exportNodes([parent, child]);
  expect(weightChannels(doc)).toHaveLength(1);
  expect(maxDelta(doc, 1)).toEqual([0, 0, 0]);
});
