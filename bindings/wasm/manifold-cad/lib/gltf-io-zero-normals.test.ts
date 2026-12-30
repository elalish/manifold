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

import {Document} from '@gltf-transform/core';
import type {Mesh as ManifoldMesh} from 'manifold-3d';
import {afterEach, beforeAll, expect, suite, test} from 'vitest';

import {fillZeroNormals, fromArrayBuffer, toArrayBuffer} from './gltf-io.ts';
import type {Attribute} from './gltf-io.ts';
import {importManifold} from './import-model.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => await wasm.getManifoldModule());
afterEach(() => worker.cleanup());

// A sphere with normals, minus a cube without: the cube's faces get no
// normals from the Boolean.
const smoothThenCut = `
  import {GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';
  const node = new GLTFNode();
  node.manifold = Manifold.sphere(10, 48)
                      .calculateNormals(50)
                      .subtract(Manifold.cube(10).translate([2, 2, 2]));
  node.material = {attributes: ['NORMAL']};
  export default node;
`;

// Write the GLB and read it back, as the primitives' indices are only filled
// in when it's written.
const exportGLB = async (script: string) =>
    await fromArrayBuffer(await toArrayBuffer(await worker.evaluate(script)));

test('cut faces without normals get their face normal', async () => {
  const doc = await exportGLB(smoothThenCut);
  const [sphere, cut] = doc.getRoot().listMeshes()[0].listPrimitives();

  const normalsOf = (primitive: typeof sphere) => {
    const position = primitive.getAttribute('POSITION')!.getArray()!;
    const normal = primitive.getAttribute('NORMAL')!.getArray()!;
    return [...new Set(primitive.getIndices()!.getArray()!)].map(
        (vert) => ({
          position: Array.from(position.slice(3 * vert, 3 * vert + 3)),
          normal: Array.from(normal.slice(3 * vert, 3 * vert + 3))
        }));
  };

  // Every normal is a unit vector, as glTF requires.
  for (const {normal} of [...normalsOf(sphere), ...normalsOf(cut)]) {
    expect(Math.hypot(...normal)).toBeCloseTo(1, 5);
  }

  // The cut faces are flat, facing out of the solid.
  const directions =
      new Set(normalsOf(cut).map(({normal}) => normal.map(Math.round).join()));
  expect([...directions].sort()).toEqual(['0,0,1', '0,1,0', '1,0,0']);

  // The sphere keeps its smooth normals, pointing away from its center.
  for (const {position, normal} of normalsOf(sphere)) {
    const radius = Math.hypot(...position);
    if (radius < 9.9) continue;
    const cos = position.reduce((sum, x, i) => sum + x * normal[i], 0) / radius;
    expect(cos).toBeGreaterThan(0.999);
  }
});

test('the mesh stays manifold after its corners are split', async () => {
  const glb = await toArrayBuffer(await worker.evaluate(smoothThenCut));
  const {Manifold} = wasm.getManifoldModuleSync()!;
  const expected = Manifold.sphere(10, 48).calculateNormals(50).subtract(
      Manifold.cube(10).translate([2, 2, 2]));

  const manifold = await importManifold(glb, {mimetype: 'model/gltf-binary'});
  expect(manifold.status()).toBe('NoError');
  expect(manifold.volume()).toBeCloseTo(expected.volume(), 3);
  expect(manifold.genus()).toBe(expected.genus());
  expect(manifold.numVert()).toBe(expected.numVert());
});

test.each(['setMorphStart', 'setMorphEnd'])(
    'the copied corners get morph targets with %s', async (setMorph) => {
      const doc = await exportGLB(
          smoothThenCut
              .replace(
                  '{GLTFNode, Manifold}', `{GLTFNode, Manifold, ${setMorph}}`)
              .replace(
                  'export default node;',
                  `${setMorph}(node.manifold, (v) => { v[2] *= 2; });
                   export default node;`));
      const [sphere, cut] = doc.getRoot().listMeshes()[0].listPrimitives();
      for (const primitive of [sphere, cut]) {
        const position = primitive.getAttribute('POSITION')!;
        const [target] = primitive.listTargets();
        const morph = target.getAttribute('POSITION')!;
        expect(morph.getCount()).toBe(position.getCount());
        expect(Array.from(morph.getArray()!).every(Number.isFinite)).toBe(true);
      }
    });

suite('fillZeroNormals', () => {
  const doc = new Document();
  const material = doc.createMaterial();
  // Two triangles of a run that outputs normals: the first has zero normals,
  // the second has normals set by hand, such as with setProperties().
  const mesh = {
    numProp: 6,
    numVert: 6,
    vertProperties: new Float32Array([
      0, 0, 0, 0, 0, 0,  //
      1, 0, 0, 0, 0, 0,  //
      0, 1, 0, 0, 0, 0,  //
      0, 0, 1, 1, 0, 0,  //
      1, 0, 1, 1, 0, 0,  //
      0, 1, 1, 1, 0, 0,
    ]),
    triVerts: new Uint32Array([0, 1, 2, 3, 4, 5]),
    runIndex: new Uint32Array([0, 6]),
    runOriginalID: new Uint32Array([7]),
  } as unknown as ManifoldMesh;
  const withNormal = (attributes: Attribute[]) =>
      new Map([[7, {material, attributes}]]);

  test('fills zero normals only', () => {
    const filled = fillZeroNormals(mesh, withNormal(['POSITION', 'NORMAL']));
    expect(Array.from(filled.vertProperties).map((x) => x + 0)).toEqual([
      0, 0, 0, 0, 0, 1,  //
      1, 0, 0, 0, 0, 1,  //
      0, 1, 0, 0, 0, 1,  //
      0, 0, 1, 1, 0, 0,  //
      1, 0, 1, 1, 0, 0,  //
      0, 1, 1, 1, 0, 0,
    ]);
  });

  test('leaves runs that don\'t output normals alone', () => {
    expect(fillZeroNormals(mesh, withNormal(['POSITION', 'SKIP_3'])))
        .toBe(mesh);
    expect(fillZeroNormals(mesh, new Map())).toBe(mesh);
  });

  test('copies a vertex shared by faces that point different ways', () => {
    // Two triangles sharing the edge 0-1, at a right angle.
    const corner = {
      ...mesh,
      numVert: 4,
      vertProperties: new Float32Array([
        0, 0, 0,  0, 0, 0,  //
        1, 0, 0,  0, 0, 0,  //
        0, 1, 0,  0, 0, 0,  //
        0, 0, -1, 0, 0, 0,
      ]),
      triVerts: new Uint32Array([0, 1, 2, 1, 0, 3]),
    } as unknown as ManifoldMesh;
    const filled = fillZeroNormals(corner, withNormal(['POSITION', 'NORMAL']));

    expect(filled.numVert).toBe(6);
    expect(Array.from(filled.triVerts)).toEqual([0, 1, 2, 4, 5, 3]);
    expect(Array.from(filled.mergeFromVert!)).toEqual([4, 5]);
    expect(Array.from(filled.mergeToVert!)).toEqual([1, 0]);
    const normal = (vert: number) =>
        Array.from(filled.vertProperties.slice(6 * vert + 3, 6 * vert + 6))
            .map((x) => x + 0);  // -0 to 0
    expect([0, 1, 2].map(normal)).toEqual([[0, 0, 1], [0, 0, 1], [0, 0, 1]]);
    expect([3, 4, 5].map(normal)).toEqual([[0, -1, 0], [0, -1, 0], [0, -1, 0]]);
  });
});
