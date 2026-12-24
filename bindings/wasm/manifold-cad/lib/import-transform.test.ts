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

// Transforms set on an imported model apply on top of the import's own
// conversion from glTF metres and +Y up, measured in the exported file.

import {Accessor, Document, type vec3, type vec4, WebIO} from '@gltf-transform/core';
import type {Box} from 'manifold-3d';
import {afterEach, beforeAll, expect, suite, test} from 'vitest';

import {toArrayBuffer} from './export-model.ts';
import {type BaseGLTFNode, GLTFNode} from './gltf-node.ts';
import {fromArrayBuffer, importManifold, importModel} from './import-model.ts';
import {cleanup, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import * as wasm from './wasm.ts';

beforeAll(async () => await wasm.getManifoldModule());
afterEach(() => cleanup());

const glb = {
  mimetype: 'model/gltf-binary'
};

// A box of the given size in metres, centred on its node's origin.
function addBox(doc: Document, [x, y, z]: vec3) {
  const corners = [];
  for (let i = 0; i < 8; ++i) {
    corners.push(
        i & 1 ? x / 2 : -x / 2, i & 2 ? y / 2 : -y / 2, i & 4 ? z / 2 : -z / 2);
  }
  const buffer = doc.getRoot().listBuffers()[0];
  const position = doc.createAccessor()
                       .setBuffer(buffer)
                       .setType(Accessor.Type.VEC3)
                       .setArray(new Float32Array(corners));
  const indices =
      doc.createAccessor().setBuffer(buffer).setType('SCALAR').setArray(
          new Uint16Array([
            0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
            2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5
          ]));
  return doc.createMesh().addPrimitive(doc.createPrimitive()
                                           .setAttribute('POSITION', position)
                                           .setIndices(indices));
}

interface Authored {
  size: vec3;
  translation?: vec3;
  rotation?: vec4;
  scale?: vec3;
}

// A GLB with one root node per box.
async function makeGLB(...boxes: Authored[]) {
  const doc = new Document();
  doc.createBuffer();
  const scene = doc.createScene();
  for (const {size, translation, rotation, scale} of boxes) {
    const node = doc.createNode().setMesh(addBox(doc, size));
    if (translation) node.setTranslation(translation);
    if (rotation) node.setRotation(rotation);
    if (scale) node.setScale(scale);
    scene.addChild(node);
  }
  const bytes = await new WebIO().writeBinary(doc);
  return bytes.buffer.slice(
             bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as
      ArrayBuffer;
}

// The bounds, in mm, of everything exported for these nodes.
async function exportedBounds(nodes: BaseGLTFNode[]): Promise<Box> {
  const doc = await GLTFNodesToGLTFDoc(nodes);
  const model = await importManifold(await toArrayBuffer(doc, glb), glb);
  return model.boundingBox();
}

function expectBox(box: Box, min: vec3, max: vec3) {
  for (let i = 0; i < 3; ++i) {
    expect(box.min[i]).toBeCloseTo(min[i], 3);
    expect(box.max[i]).toBeCloseTo(max[i], 3);
  }
}

suite('Transforms on an imported single-node model', () => {
  test('keep its size', async () => {
    const node =
        await importModel(await makeGLB({size: [0.1, 0.02, 0.01]}), glb);
    // glTF +Y up becomes +Z up.
    expectBox(await exportedBounds([node]), [-50, -5, -10], [50, 5, 10]);
  });

  test('scale it from millimetres', async () => {
    const node = await importModel(await makeGLB({size: [0.1, 0.1, 0.1]}), glb);
    node.scale = [2, 2, 2];
    expectBox(
        await exportedBounds([node]), [-100, -100, -100], [100, 100, 100]);
  });

  test('rotate it after the change of up axis', async () => {
    const node =
        await importModel(await makeGLB({size: [0.1, 0.02, 0.01]}), glb);
    node.rotation = [0, 0, 90];
    expectBox(await exportedBounds([node]), [-5, -50, -10], [5, 50, 10]);
  });

  test('translate it in millimetres', async () => {
    const node = await importModel(await makeGLB({size: [0.1, 0.1, 0.1]}), glb);
    node.translation = [250, 0, 0];
    node.scale = [2, 2, 2];
    expectBox(await exportedBounds([node]), [150, -100, -100], [350, 100, 100]);
  });

  test('compose with transforms authored in the file', async () => {
    // 0.1 m right and doubled in the file: 200 mm wide, centred at x = 100.
    const node = await importModel(
        await makeGLB({
          size: [0.1, 0.1, 0.1],
          translation: [0.1, 0, 0],
          scale: [2, 2, 2]
        }),
        glb);
    node.scale = [3, 3, 3];
    expectBox(await exportedBounds([node]), [0, -300, -300], [600, 300, 300]);
  });

  test('leave its children in millimetres', async () => {
    const {Manifold} = wasm.getManifoldModuleSync()!;
    const node = await importModel(await makeGLB({size: [0.1, 0.1, 0.1]}), glb);
    const child = new GLTFNode(node);
    child.manifold = Manifold.cube([10, 10, 10]);
    child.translation = [100, 0, 0];
    const box = await exportedBounds([node, child]);
    expectBox(box, [-50, -50, -50], [110, 50, 50]);
  });
});

suite('Transforms on an imported multi-node model', () => {
  test('scale and rotate the whole model', async () => {
    const node = await importModel(
        await makeGLB(
            {size: [0.1, 0.1, 0.1], translation: [-0.1, 0, 0]},
            {size: [0.1, 0.1, 0.1], translation: [0.1, 0, 0]}),
        glb);
    node.scale = [2, 2, 2];
    node.rotation = [0, 0, 90];
    expectBox(
        await exportedBounds([node]), [-100, -300, -100], [100, 300, 100]);
  });
});

suite('fromArrayBuffer', () => {
  test('supports legacy string argument', async () => {
    const buffer = await makeGLB({size: [0.1, 0.1, 0.1]});

    const doc = await fromArrayBuffer(buffer, glb.mimetype);

    expect(doc).toBeInstanceOf(Document);
  });

  test('supports ImportOptions argument', async () => {
    const buffer = await makeGLB({size: [0.1, 0.1, 0.1]});

    const doc = await fromArrayBuffer(buffer, glb);

    expect(doc).toBeInstanceOf(Document);
  });
});