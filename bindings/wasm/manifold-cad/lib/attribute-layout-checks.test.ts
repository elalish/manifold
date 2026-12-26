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
import type {GLTF, TypedArray} from '@gltf-transform/core';
import * as validator from 'gltf-validator';
import {afterEach, beforeAll, expect, test} from 'vitest';

import {readMesh, toArrayBuffer} from './gltf-io.ts';
import {cleanup as cleanupImport, importManifold} from './import-model.ts';
import {cleanup as cleanupMaterials, listAttributes} from './material.ts';
import {cleanup as cleanupScene} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

beforeAll(async () => {
  await getManifoldModule();
});

afterEach(() => {
  cleanupScene();
  cleanupImport();
  cleanupMaterials();
});

const glb = 'model/gltf-binary';

const corners = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
  [0, 1, 1]
];
const faces = [
  0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
  3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5
];
const types: GLTF.AccessorType[] = ['SCALAR', 'VEC2', 'VEC3', 'VEC4'];

type Run = Record<string, {width: number, value: (i: number) => number}>;

/**
 * A valid glTF file with one cube per entry of `runs`, each its own primitive
 * of one mesh. Every cube has the complete sets TEXCOORD_0 to TEXCOORD_2 and
 * COLOR_0 to COLOR_1, and a material whose texture uses TEXCOORD_2. Each run
 * then sets each of its attributes to `width` channels of `value(channel)` at
 * every vertex, replacing the set of that name if it has one.
 */
async function cubesGLB(runs: Run[]) {
  const doc = new Document();
  const buffer = doc.createBuffer();
  const accessor = (type: GLTF.AccessorType, array: TypedArray) =>
      doc.createAccessor().setBuffer(buffer).setType(type).setArray(array);
  const perCorner = (width: number, f: (v: number, i: number) => number) =>
      new Float32Array(corners.flatMap(
          (_, v) => Array.from({length: width}, (_, i) => f(v, i))));
  const texture =
      doc.createTexture('pixel')
          .setMimeType('image/png')
          .setImage(Uint8Array.from(
              atob(
                  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8' +
                  '/x8AAwMCAO+jmZYAAAAASUVORK5CYII='),
              c => c.charCodeAt(0)));
  const mesh = doc.createMesh();
  runs.forEach((attributes, run) => {
    const material =
        doc.createMaterial('run' + run).setBaseColorTexture(texture);
    material.getBaseColorTextureInfo()!.setTexCoord(2);
    const primitive =
        doc.createPrimitive()
            .setMaterial(material)
            .setAttribute(
                'POSITION',
                accessor(
                    'VEC3',
                    perCorner(3, (v, i) => corners[v][i] + (i ? 0 : 3 * run))))
            .setIndices(accessor('SCALAR', new Uint16Array(faces)));
    for (let set = 0; set < 3; ++set) {
      primitive.setAttribute(
          'TEXCOORD_' + set,
          accessor('VEC2', perCorner(2, (v, i) => (v + set + i) / 16)));
    }
    for (let set = 0; set < 2; ++set) {
      primitive.setAttribute(
          'COLOR_' + set,
          accessor('VEC3', perCorner(3, (v, i) => (v + set + i) / 16)));
    }
    for (const [name, {width, value}] of Object.entries(attributes)) {
      primitive.setAttribute(
          name,
          accessor(types[width - 1], perCorner(width, (_, i) => value(i))));
    }
    mesh.addPrimitive(primitive);
  });
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  return await toArrayBuffer(doc);
}

async function expectValid(bytes: ArrayBuffer) {
  const {issues} = await validator.validateBytes(new Uint8Array(bytes));
  expect(issues.numErrors).toBe(0);
}

test('Runs that give an attribute different widths are rejected', async () => {
  const bytes = await cubesGLB([
    {_FLOW: {width: 1, value: () => 100}},
    {_FLOW: {width: 3, value: i => 200 + i}},
  ]);
  await expectValid(bytes);
  await expect(importManifold(bytes, {mimetype: glb}))
      .rejects.toThrowError(
          'Attribute _FLOW has 1 channel in one primitive and 3 in another');
});

test('COLOR_n of three and four channels in one mesh is rejected', async () => {
  const bytes = await cubesGLB([
    {COLOR_1: {width: 3, value: i => [0.5, 0.375, 0.25][i]}},
    {COLOR_1: {width: 4, value: i => [0.375, 0.25, 0.125, 0][i]}},
  ]);
  await expectValid(bytes);
  await expect(importManifold(bytes, {mimetype: glb}))
      .rejects.toThrowError(
          'Attribute COLOR_1 has 3 channels in one primitive and 4 in another');
});

const rgba = [
  {COLOR_1: {width: 4, value: (i: number) => [0.5, 0.375, 0.25, 1][i]}},
  {COLOR_1: {width: 4, value: (i: number) => [0.375, 0.25, 0.125, 0][i]}},
];

test('COLOR_n of four channels keeps its alpha', async () => {
  const part = await importManifold(await cubesGLB(rgba), {mimetype: glb});
  const color = listAttributes(part).find(({name}) => name === 'COLOR_1')!;
  expect(color.width).toBe(4);
  const mesh = part.getMesh();
  const alphas = new Set<number>();
  for (let vert = 0; vert < mesh.numVert; ++vert) {
    alphas.add(mesh.vertProperties[vert * mesh.numProp + color.channel + 3]);
  }
  expect([...alphas].sort()).toEqual([0, 1]);
});

test('Only the attributes read are checked for their widths', () => {
  const doc = new Document();
  const buffer = doc.createBuffer();
  const accessor = (type: GLTF.AccessorType, array: TypedArray) =>
      doc.createAccessor().setBuffer(buffer).setType(type).setArray(array);
  const mesh = doc.createMesh();
  for (const width of [1, 2]) {
    mesh.addPrimitive(
        doc.createPrimitive()
            .setAttribute(
                'POSITION',
                accessor('VEC3', new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])))
            .setAttribute(
                '_X', accessor(types[width - 1], new Float32Array(3 * width))));
  }
  expect(() => readMesh(mesh)).toThrowError('Attribute _X has 1 channel');
  expect(readMesh(mesh, ['POSITION'])!.mesh.numProp).toBe(3);
});

test('COLOR_0 keeps three channels, as before', async () => {
  // attributeDefs gives COLOR_0 three channels, so an alpha is not read.
  const part = await importManifold(
      await cubesGLB([
        {COLOR_0: {width: 3, value: i => [0.5, 0.375, 0.25][i]}},
        {COLOR_0: {width: 4, value: i => [0.375, 0.25, 0.125, 0][i]}},
      ]),
      {mimetype: glb});
  expect(listAttributes(part).find(({name}) => name === 'COLOR_0'))
      .toEqual({name: 'COLOR_0', channel: 7, width: 3});
});
