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

import type {Primitive} from '@gltf-transform/core';
import {afterEach, beforeAll, expect, test} from 'vitest';

import {fromArrayBuffer, toArrayBuffer} from './gltf-io.ts';
import {importManifold} from './import-model.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => await wasm.getManifoldModule());
afterEach(() => worker.cleanup());

// A sphere with normals, minus a cube without: the cube's faces have no
// normals after the Boolean.
const smoothThenCut = (cutter = 'Manifold.cube(10).translate([2, 2, 2])') => `
  import {GLTFNode, Manifold, setMaterial, setMorphEnd, setMorphStart}
      from 'manifold-cad/manifoldCAD';
  const node = new GLTFNode();
  node.manifold = Manifold.sphere(10, 48).calculateNormals(50).subtract(
      ${cutter});
  node.material = {attributes: ['NORMAL']};
  export default node;
`;

// Write the GLB and read it back, as the primitives' indices are only filled
// in when it's written.
const exportGLB = async (script: string) =>
    await fromArrayBuffer(await toArrayBuffer(await worker.evaluate(script)));

const vertsOf =
    (primitive: Primitive) => [...new Set(primitive.getIndices()!.getArray()!)];

// glTF requires every entry of a NORMAL accessor to be a unit vector.
const expectUnitNormals = (primitives: Primitive[]) => {
  for (const primitive of primitives) {
    const normal = primitive.getAttribute('NORMAL')?.getArray();
    for (let i = 0; normal && i < normal.length; i += 3) {
      expect(Math.hypot(normal[i], normal[i + 1], normal[i + 2]))
          .toBeCloseTo(1, 5);
    }
  }
};

test('faces without normals are exported without NORMAL', async () => {
  const doc = await exportGLB(smoothThenCut());
  const primitives = doc.getRoot().listMeshes()[0].listPrimitives();
  const [sphere, cut] = primitives;

  expect(cut.getAttribute('NORMAL')).toBeNull();
  expectUnitNormals(primitives);

  // The sphere keeps its smooth normals, pointing away from its center.
  const position = sphere.getAttribute('POSITION')!.getArray()!;
  const normal = sphere.getAttribute('NORMAL')!.getArray()!;
  for (const vert of vertsOf(sphere)) {
    const p = Array.from(position.slice(3 * vert, 3 * vert + 3));
    const radius = Math.hypot(...p);
    if (radius < 9.9) continue;
    const cos = p.reduce((sum, x, i) => sum + x * normal[3 * vert + i], 0);
    expect(cos / radius).toBeGreaterThan(0.999);
  }
});

test(
    'a cut part with its own material is exported without NORMAL', async () => {
      const doc = await exportGLB(smoothThenCut(
          'setMaterial(Manifold.cube(10).translate([2, 2, 2]), ' +
          '{baseColorFactor: [1, 0, 0]})'));
      const primitives = doc.getRoot().listMeshes()[0].listPrimitives();
      expect(primitives[1].getAttribute('NORMAL')).toBeNull();
      expectUnitNormals(primitives);
    });

test.each(['setMorphStart', 'setMorphEnd'])(
    'faces without normals morph without NaNs with %s', async (setMorph) => {
      const doc = await exportGLB(
          smoothThenCut().replace(
              'export default node;',
              `${setMorph}(node.manifold, (v) => { v[2] *= 2; });
           export default node;`));
      const primitives = doc.getRoot().listMeshes()[0].listPrimitives();
      expectUnitNormals(primitives);
      for (const primitive of primitives) {
        for (const target of primitive.listTargets()) {
          for (const accessor of target.listAttributes()) {
            expect(Array.from(accessor.getArray()!).every(Number.isFinite))
                .toBe(true);
          }
        }
      }
    });

test('the mesh round-trips as the same manifold', async () => {
  const glb = await toArrayBuffer(await worker.evaluate(smoothThenCut()));
  const {Manifold} = wasm.getManifoldModuleSync()!;
  const expected = Manifold.sphere(10, 48).calculateNormals(50).subtract(
      Manifold.cube(10).translate([2, 2, 2]));

  const manifold = await importManifold(glb, {mimetype: 'model/gltf-binary'});
  expect(manifold.status()).toBe('NoError');
  expect(manifold.volume()).toBeCloseTo(expected.volume(), 3);
  expect(manifold.genus()).toBe(expected.genus());
  expect(manifold.numVert()).toBe(expected.numVert());
});

test.each([
  ['', false],
  ['.flagNormals(true)', true],
])('normals from setProperties()%s are exported: %s',
   async (flag, exported) => {
     const doc = await exportGLB(`
    import {GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';
    const node = new GLTFNode();
    node.manifold = Manifold.sphere(10, 24).setProperties(3, (n, p) => {
      const r = Math.hypot(p[0], p[1], p[2]);
      n[0] = p[0] / r; n[1] = p[1] / r; n[2] = p[2] / r;
    })${flag};
    node.material = {attributes: ['NORMAL']};
    export default node;
  `);
     const [primitive] = doc.getRoot().listMeshes()[0].listPrimitives();
     expect(primitive.getAttribute('NORMAL') !== null).toBe(exported);
   });
