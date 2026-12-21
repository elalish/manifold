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

// Each clone of an imported model is exported as its own copy, sharing the
// imported meshes and materials.

import {Accessor, Document, type Node, type vec3, WebIO} from '@gltf-transform/core';
import {afterEach, beforeAll, expect, suite, test} from 'vitest';

import {toArrayBuffer} from './export-model.ts';
import type {BaseGLTFNode} from './gltf-node.ts';
import {importManifold, importModel} from './import-model.ts';
import {cleanup, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import * as wasm from './wasm.ts';

beforeAll(async () => await wasm.getManifoldModule());
afterEach(() => cleanup());

const glb = {
  mimetype: 'model/gltf-binary'
};

// A 0.1 m cube centred on its node's origin.
function addCube(doc: Document, colour: number[]) {
  const corners = [];
  for (let i = 0; i < 8; ++i) {
    corners.push(
        i & 1 ? 0.05 : -0.05, i & 2 ? 0.05 : -0.05, i & 4 ? 0.05 : -0.05);
  }
  const buffer = doc.getRoot().listBuffers()[0];
  const position = doc.createAccessor()
                       .setBuffer(buffer)
                       .setType(Accessor.Type.VEC3)
                       .setArray(new Float32Array(corners));
  const indices = doc.createAccessor()
                      .setBuffer(buffer)
                      .setType(Accessor.Type.SCALAR)
                      .setArray(new Uint16Array([
                        0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
                        2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5
                      ]));
  const material = doc.createMaterial().setBaseColorFactor(
      [...colour, 1] as [number, number, number, number]);
  return doc.createMesh().addPrimitive(doc.createPrimitive()
                                           .setAttribute('POSITION', position)
                                           .setIndices(indices)
                                           .setMaterial(material));
}

// One cube, or a cube with a red child cube 0.2 m along x.
async function makeGLB(nested: boolean) {
  const doc = new Document();
  doc.createBuffer();
  const root = doc.createNode('part').setMesh(addCube(doc, [0, 0, 1]));
  if (nested) {
    root.addChild(
        doc.createNode('tab').setMesh(addCube(doc, [1, 0, 0])).setTranslation([
          0.2, 0, 0
        ]));
  }
  doc.createScene().addChild(root);
  const bytes = await new WebIO().writeBinary(doc);
  return bytes.buffer.slice(
             bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as
      ArrayBuffer;
}

async function exported(nodes: BaseGLTFNode[]) {
  const doc = await GLTFNodesToGLTFDoc(nodes);
  const model = await importManifold(await toArrayBuffer(doc, glb), glb);
  const meshNodes = doc.getRoot().listNodes().filter((n) => n.getMesh());
  return {doc, box: model.boundingBox(), volume: model.volume(), meshNodes};
}

// The x coordinate of a node's origin in the exported scene, in mm.
const worldX = (node: Node) => node.getWorldTranslation()[0] * 1000;

suite('Cloning an imported model', () => {
  test('exports every clone of a single-node model', async () => {
    const left = await importModel(await makeGLB(false), glb);
    const middle = left.clone();
    const right = left.clone();
    left.name = 'left';
    left.translation = [-150, 0, 0];
    middle.name = 'middle';
    right.name = 'right';
    right.translation = [150, 0, 0];

    const {doc, box, volume, meshNodes} = await exported([left, middle, right]);

    expect(meshNodes.length).toBe(3);
    expect(volume).toBeCloseTo(3 * 100 ** 3, -1);
    expect(box.min[0]).toBeCloseTo(-200, 3);
    expect(box.max[0]).toBeCloseTo(200, 3);
    const names = doc.getRoot().listNodes().map((n) => n.getName());
    expect(names).toEqual(expect.arrayContaining(['left', 'middle', 'right']));
    // The clones share one mesh and one material.
    expect(doc.getRoot().listMeshes().length).toBe(1);
    expect(doc.getRoot().listMaterials().length).toBe(1);
  });

  test(
      'exports clones of a nested model with their own transforms',
      async () => {
        const original = await importModel(await makeGLB(true), glb);
        const copy = original.clone();
        original.translation = [0, -500, 0];
        copy.translation = [0, 500, 0];
        copy.rotation = [0, 0, 180];
        copy.scale = [2, 2, 2];

        const {doc, box, volume, meshNodes} = await exported([original, copy]);

        expect(meshNodes.length).toBe(4);
        // Two cubes of 100 mm, then two of 200 mm.
        expect(volume).toBeCloseTo(2 * 100 ** 3 + 2 * 200 ** 3, -1);
        // The copy is turned, so its tab points along -x.
        const tabs = meshNodes.filter((n) => n.getName() === 'tab');
        expect(tabs.map(worldX).sort((a, b) => a - b)).toEqual([
          expect.closeTo(-400, 3), expect.closeTo(200, 3)
        ]);
        expect(box.min[0]).toBeCloseTo(-500, 3);
        expect(box.max[0]).toBeCloseTo(250, 3);
        // Each child stays with its own parent.
        for (const tab of tabs) {
          expect(tab.getParentNode()!.getName()).toBe('part');
        }
        expect(doc.getRoot().listMeshes().length).toBe(2);
        expect(doc.getRoot().listMaterials().length).toBe(2);
      });

  test('animates clones of a skinned model independently', async () => {
    const source = new Document();
    source.createBuffer();
    const joint = source.createNode('joint');
    const skinned = source.createNode('skinned')
                        .setMesh(addCube(source, [0, 0, 1]))
                        .setSkin(source.createSkin().addJoint(joint));
    source.createScene().addChild(joint).addChild(skinned);
    const bytes = await new WebIO().writeBinary(source);
    const original = await importModel(bytes.slice().buffer, glb);

    const copy = original.clone();
    original.translation = (t: number) => [-100 * t, 0, 0];
    copy.translation = (t: number) => [100 * t, 0, 0];

    const {doc, meshNodes} = await exported([original, copy]);

    expect(meshNodes.length).toBe(2);
    expect(doc.getRoot().listSkins().length).toBe(2);
    expect(doc.getRoot().listMeshes().length).toBe(1);
    const [animation] = doc.getRoot().listAnimations();
    const animated = animation.listChannels().map((c) => c.getTargetNode());
    expect(new Set(animated).size).toBe(2);
    // Joints place a skinned mesh, so each clone's must move with it.
    for (const node of meshNodes) {
      const [ownJoint] = node.getSkin()!.listJoints();
      const imported = ownJoint.getParentNode()!;
      expect(imported).toBe(node.getParentNode());
      expect(animated.includes(imported.getParentNode())).toBe(true);
    }
  });

  test('leaves a separate import of the same file unchanged', async () => {
    const buffer = await makeGLB(false);
    const left = await importModel(buffer, glb);
    const right = await importModel(buffer, glb);
    left.translation = [-150, 0, 0];
    right.translation = [150, 0, 0];

    const {meshNodes, volume} = await exported([left, right]);

    expect(meshNodes.length).toBe(2);
    expect(volume).toBeCloseTo(2 * 100 ** 3, -1);
  });
});
