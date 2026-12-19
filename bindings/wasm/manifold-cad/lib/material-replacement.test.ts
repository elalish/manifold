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

import {Accessor, Document, WebIO} from '@gltf-transform/core';
import type {Manifold, ManifoldToplevel} from 'manifold-3d';
import {afterEach, beforeAll, expect, test} from 'vitest';

import {setupIO} from './gltf-io.ts';
import type {GLTFMaterial} from './gltf-node.ts';
import {GLTFNode} from './gltf-node.ts';
import {gltfDocToManifold} from './import-model.ts';
import {setMaterial} from './material.ts';
import {cleanup, GLTFNodesToGLTFDoc, manifoldToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

let wasm: ManifoldToplevel;
const models: Manifold[] = [];
const orange: GLTFMaterial = {
  baseColorFactor: [1, 0.5, 0]
};

function keep(model: Manifold): Manifold {
  models.push(model);
  return model;
}

beforeAll(async () => {
  wasm = await getManifoldModule();
});

afterEach(() => {
  cleanup();
  for (const model of models.splice(0)) model.delete();
});

function importCube(secondUV: 'TEXCOORD_0'|'TEXCOORD_1' = 'TEXCOORD_0') {
  const doc = new Document();
  const buffer = doc.createBuffer();
  const {vertProperties, triVerts} = keep(wasm.Manifold.cube()).getMesh();
  const positions = doc.createAccessor()
                        .setBuffer(buffer)
                        .setType(Accessor.Type.VEC3)
                        .setArray(vertProperties);
  const normals = new Float32Array(vertProperties.length);
  const uv = new Float32Array(vertProperties.length / 3 * 2);
  for (let v = 0; v < vertProperties.length / 3; ++v) {
    normals[3 * v + 1] = 1;
    uv[2 * v] = vertProperties[3 * v];
    uv[2 * v + 1] = vertProperties[3 * v + 2];
  }
  const normalAccessor = doc.createAccessor()
                             .setBuffer(buffer)
                             .setType(Accessor.Type.VEC3)
                             .setArray(normals);
  const uvAccessor = doc.createAccessor()
                         .setBuffer(buffer)
                         .setType(Accessor.Type.VEC2)
                         .setArray(uv);
  const mesh = doc.createMesh();
  const split = triVerts.length / 2;
  for (const [indices, semantic, color] of [
           [triVerts.slice(0, split), 'TEXCOORD_0', [1, 0, 0, 1]],
           [triVerts.slice(split), secondUV, [0, 0, 1, 1]],
  ] as const) {
    const indexAccessor = doc.createAccessor()
                              .setBuffer(buffer)
                              .setType(Accessor.Type.SCALAR)
                              .setArray(indices);
    mesh.addPrimitive(
        doc.createPrimitive()
            .setMaterial(doc.createMaterial().setBaseColorFactor([...color]))
            .setIndices(indexAccessor)
            .setAttribute('POSITION', positions)
            .setAttribute('NORMAL', normalAccessor)
            .setAttribute(semantic, uvAccessor));
  }
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  return keep(gltfDocToManifold(doc));
}

test(
    'exports replacement color with the imported normals and UVs', async () => {
      const imported = importCube();
      const fallback = new GLTFNode();
      fallback.name = 'fallback';
      fallback.manifold = imported;
      fallback.material = orange;
      const replacement = new GLTFNode();
      replacement.name = 'replacement';
      replacement.manifold = keep(setMaterial(imported, orange));
      const doc = await GLTFNodesToGLTFDoc([fallback, replacement]);
      const io = setupIO(new WebIO());
      const exported = await io.readBinary(await io.writeBinary(doc));
      const findPrimitives = (name: string) =>
          exported.getRoot()
              .listNodes()
              .find(
                  node => node.getName() === name)!.getMesh()!.listPrimitives();
      const original = findPrimitives('fallback');
      const replaced = findPrimitives('replacement');

      expect(original.map(p => p.getMaterial()!.getBaseColorFactor()))
          .toEqual(expect.arrayContaining([[1, 0, 0, 1], [0, 0, 1, 1]]));
      const countIndices = (primitives: typeof original) => primitives.reduce(
          (count, p) => count + p.getIndices()!.getCount(), 0);
      expect(countIndices(replaced)).toBe(countIndices(original));
      expect(replacement.manifold.numTri()).toBe(imported.numTri());
      expect(orange.attributes).toBeUndefined();
      for (const p of replaced) {
        expect(p.getMaterial()!.getBaseColorFactor()).toEqual([1, 0.5, 0, 1]);
        for (const semantic of ['NORMAL', 'TEXCOORD_0']) {
          expect(p.getAttribute(semantic)?.getArray())
              .toEqual(original[0].getAttribute(semantic)!.getArray());
        }
      }
    });

test.each<{attributes: NonNullable<GLTFMaterial['attributes']>}>([
  {attributes: []},
  {attributes: ['NORMAL']},
])('uses an explicit attribute layout $attributes', async ({attributes}) => {
  const model = keep(setMaterial(importCube(), {...orange, attributes}));
  const doc = await manifoldToGLTFDoc(model);
  for (const primitive of doc.getRoot().listMeshes()[0].listPrimitives()) {
    expect(primitive.listSemantics()).toEqual(['POSITION', ...attributes]);
  }
});

test('does not infer a layout for runs with different semantics', async () => {
  const model = keep(setMaterial(importCube('TEXCOORD_1'), orange));
  const doc = await manifoldToGLTFDoc(model);
  for (const primitive of doc.getRoot().listMeshes()[0].listPrimitives()) {
    expect(primitive.listSemantics()).toEqual(['POSITION']);
  }
});

test(
    'does not inherit a layout after vertex properties have been removed',
    async () => {
      const reduced = keep(importCube().setProperties(1, () => [0]));
      const model = keep(setMaterial(reduced, orange));
      const doc = await manifoldToGLTFDoc(model);
      for (const primitive of doc.getRoot().listMeshes()[0].listPrimitives()) {
        expect(primitive.listSemantics()).toEqual(['POSITION']);
      }
    });
