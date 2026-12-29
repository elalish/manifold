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

import {Accessor, Document} from '@gltf-transform/core';
import type {GLTF, Primitive, TypedArray} from '@gltf-transform/core';
import * as validator from 'gltf-validator';
import type {Manifold, Mesh as ManifoldMesh} from 'manifold-3d';
import {afterEach, beforeAll, expect, test} from 'vitest';

import {fromArrayBuffer, readMesh, toArrayBuffer, writeMesh} from './gltf-io.ts';
import type {Properties} from './gltf-io.ts';
import {GLTFNode} from './gltf-node.ts';
import {cleanup as cleanupImport, importManifold} from './import-model.ts';
import {cleanup as cleanupMaterials, listAttributes, setMaterial} from './material.ts';
import {cleanup as cleanupScene, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule, getManifoldModuleSync} from './wasm.ts';

beforeAll(async () => {
  await getManifoldModule();
});

afterEach(() => {
  cleanupScene();
  cleanupImport();
  cleanupMaterials();
});

const glb = 'model/gltf-binary';

async function expectValid(bytes: ArrayBuffer) {
  const {issues} = await validator.validateBytes(new Uint8Array(bytes));
  expect(issues.numErrors).toBe(0);
}

/**
 * Export a manifold as GLB, as ManifoldCAD does.
 */
async function exportGLB(manifold: Manifold) {
  const node = new GLTFNode();
  node.manifold = manifold;
  return await toArrayBuffer(await GLTFNodesToGLTFDoc([node]));
}

/**
 * A unit cube whose vertex v has `_TEMP` = 20 + v, as GLB.
 */
async function tempCubeGLB() {
  const {Manifold} = getManifoldModuleSync()!;
  const cube = Manifold.cube();
  const source = cube.getMesh();
  cube.delete();

  const doc = new Document();
  const buffer = doc.createBuffer();
  const accessor = (type: GLTF.AccessorType, array: TypedArray) =>
      doc.createAccessor().setBuffer(buffer).setType(type).setArray(array);
  const temps = Float32Array.from({length: source.numVert}, (_, v) => 20 + v);
  const primitive =
      doc.createPrimitive()
          .setAttribute(
              'POSITION',
              accessor(Accessor.Type.VEC3, source.vertProperties as TypedArray))
          .setIndices(
              accessor(Accessor.Type.SCALAR, source.triVerts as TypedArray))
          .setAttribute('_TEMP', accessor(Accessor.Type.SCALAR, temps));
  doc.createScene().addChild(
      doc.createNode().setMesh(doc.createMesh().addPrimitive(primitive)));
  return await toArrayBuffer(doc);
}

/**
 * The primitives of the first mesh of a GLB.
 */
async function primitivesOf(bytes: ArrayBuffer) {
  return (await fromArrayBuffer(bytes))
      .getRoot()
      .listMeshes()[0]
      .listPrimitives();
}

/**
 * The review example: an imported part with a one-channel _TEMP, and a cube
 * painted with COLOR_0 of three channels, 3 m away.
 */
async function partAndRedCube() {
  const {Manifold} = getManifoldModuleSync()!;
  const part = await importManifold(await tempCubeGLB(), {mimetype: glb});
  const red = setMaterial(
      Manifold.cube(12).translate(3000, 0, 0).setProperties(3, (color) => {
        color[0] = 1;
        color[1] = color[2] = 0;
      }), {attributes: ['COLOR_0']});
  return {part, red};
}

test('An imported part exports with a painted part', async () => {
  const {part} = await partAndRedCube();
  // The _TEMP of each corner of the part, by position.
  const key = (mesh: ManifoldMesh, vert: number) =>
      Array
          .from(mesh.vertProperties.slice(
              vert * mesh.numProp, vert * mesh.numProp + 3))
          .map(x => Math.round(x))
          .join();
  const temps = new Map<string, number>();
  const partMesh = part.getMesh();
  for (let vert = 0; vert < partMesh.numVert; ++vert) {
    temps.set(
        key(partMesh, vert),
        partMesh.vertProperties[vert * partMesh.numProp + 3]);
  }
  expect(new Set(temps.values())).toEqual(new Set([
    20, 21, 22, 23, 24, 25, 26, 27
  ]));

  // _TEMP has one channel and COLOR_0 three, in the same channels.
  for (const redFirst of [false, true]) {
    cleanupScene();
    cleanupImport();
    cleanupMaterials();
    const {part, red} = await partAndRedCube();
    const out = await exportGLB(redFirst ? red.add(part) : part.add(red));
    await expectValid(out);
    const prims = await primitivesOf(out);
    expect(prims.length).toBe(2);
    const temp = prims.find(p => p.getAttribute('_TEMP'))!;
    const color = prims.find(p => p.getAttribute('COLOR_0'))!;
    expect(temp.listSemantics().sort()).toEqual(['POSITION', '_TEMP']);
    expect(color.listSemantics().sort()).toEqual(['COLOR_0', 'POSITION']);

    // The part keeps its eight values, and the red cube is red.
    expect(new Set(values(temp, '_TEMP'))).toEqual(new Set([
      '[20]', '[21]', '[22]', '[23]', '[24]', '[25]', '[26]', '[27]'
    ]));
    expect(values(color, 'COLOR_0')).toEqual(['[1,0,0]']);
    // The red cube's own vertices hold none of the part's _TEMP.
    const tempValues = temp.getAttribute('_TEMP')!.getArray()!;
    for (const v of new Set(color.getIndices()!.getArray()!)) {
      expect(tempValues[v]).toBe(0);
    }

    // Read back, each run keeps its own attribute, at its own corners.
    const {runProperties} =
        readMesh((await fromArrayBuffer(out)).getRoot().listMeshes()[0])!;
    expect(runProperties.map(({attributes}) => attributes).sort()).toEqual([
      ['POSITION', 'COLOR_0', 'SKIP_1'], ['POSITION', 'SKIP_3', '_TEMP']
    ]);
    const again = await importManifold(out, {mimetype: glb});
    expect(listAttributes(again)).toEqual([
      {name: 'COLOR_0', channel: 0, width: 3},
      {name: '_TEMP', channel: 3, width: 1},
    ]);
    const mesh = again.getMesh();
    let found = 0;
    for (let vert = 0; vert < mesh.numVert; ++vert) {
      const expected = temps.get(key(mesh, vert));
      if (expected === undefined) continue;
      ++found;
      expect(mesh.vertProperties[vert * mesh.numProp + 3 + 3]).toBe(expected);
    }
    expect(found).toBe(8);
  }
});

/**
 * Write the runs of `manifoldMesh` with the given layouts and attribute
 * widths into a GLB, check it and return its primitives.
 */
async function writeRuns(
    manifoldMesh: ManifoldMesh, layouts: Properties['attributes'][],
    widths: Properties['attributeWidths'] = {}, EXT_mesh_manifold = true) {
  const doc = new Document();
  const properties = new Map(layouts.map(
      (attributes, run) =>
          [run + 1, {material: null, attributes, attributeWidths: widths}]));
  const mesh = writeMesh(doc, manifoldMesh, properties, EXT_mesh_manifold);
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  const bytes = await toArrayBuffer(doc);
  await expectValid(bytes);
  return {bytes, primitives: await primitivesOf(bytes)};
}

const corners = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
  [0, 1, 1]
];
const faces = [
  0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
  3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5
];

/**
 * Two closed unit cubes, 3 apart, as runs 1 and 2, whose vertices have
 * `first(v)` and `second(v)` after the position.
 */
function twoCubes(
    first: (v: number) => number[],
    second: (v: number) => number[]): ManifoldMesh {
  const props = [first, second].flatMap(
      (values, run) =>
          corners.flatMap(([x, y, z], v) => [x + 3 * run, y, z, ...values(v)]));
  return {
    numProp: props.length / 16,
    numVert: 16,
    vertProperties: new Float32Array(props),
    triVerts: new Uint32Array([...faces, ...faces.map(v => v + 8)]),
    runIndex: new Uint32Array([0, 36, 72]),
    runOriginalID: new Uint32Array([1, 2])
  } as unknown as ManifoldMesh;
}

/**
 * The distinct values of attribute `name` at the vertices that `primitive`
 * uses, as JSON.
 */
function values(primitive: Primitive, name: string) {
  const accessor = primitive.getAttribute(name)!;
  return [...new Set([...new Set(primitive.getIndices()!.getArray()!)].map(
      v => JSON.stringify(Array.from(accessor.getElement(v, [])))))];
}

for (const EXT_mesh_manifold of [true, false]) {
  const kind = EXT_mesh_manifold ? 'with EXT_mesh_manifold' : 'as a plain mesh';

  test(
      `TEXCOORD_0 and COLOR_0 in the same channels of two runs, ${kind}`,
      async () => {
        const mesh = twoCubes(() => [0.25, 0.75, 0], () => [0.5, 0.25, 1]);
        const {primitives: [a, b]} = await writeRuns(
            mesh,
            [['POSITION', 'TEXCOORD_0', 'SKIP_1'], ['POSITION', 'COLOR_0']], {},
            EXT_mesh_manifold);
        expect(a.listSemantics().sort()).toEqual(['POSITION', 'TEXCOORD_0']);
        expect(b.listSemantics().sort()).toEqual(['COLOR_0', 'POSITION']);
        expect(values(a, 'TEXCOORD_0')).toEqual(['[0.25,0.75]']);
        expect(values(b, 'COLOR_0')).toEqual(['[0.5,0.25,1]']);
      });

  test(`Attributes in another order in each run, ${kind}`, async () => {
    // _A, then _B of two channels in one run; _B, then _A in the other.
    const mesh = twoCubes(() => [1, 2, 3], () => [5, 6, 4]);
    const widths = {_A: 1, _B: 2};
    const {bytes, primitives: [a, b]} = await writeRuns(
        mesh, [['POSITION', '_A', '_B'], ['POSITION', '_B', '_A']], widths,
        EXT_mesh_manifold);
    expect(values(a, '_A')).toEqual(['[1]']);
    expect(values(a, '_B')).toEqual(['[2,3]']);
    expect(values(b, '_A')).toEqual(['[4]']);
    expect(values(b, '_B')).toEqual(['[5,6]']);
    // One accessor per attribute.
    expect(a.getAttribute('_A') === b.getAttribute('_A')).toBe(true);
    expect(a.getAttribute('_B') === b.getAttribute('_B')).toBe(true);

    // Read back, both runs use one layout with their own values.
    const {mesh: read, runProperties} =
        readMesh((await fromArrayBuffer(bytes)).getRoot().listMeshes()[0])!;
    expect(runProperties.map(({attributes}) => attributes)).toEqual([
      ['POSITION', '_A', '_B'], ['POSITION', '_A', '_B']
    ]);
    const props = Array.from(read.vertProperties!);
    for (let vert = 0; vert < 16; ++vert) {
      expect(props.slice(6 * vert + 3, 6 * vert + 6))
          .toEqual(vert < 8 ? [1, 2, 3] : [4, 5, 6]);
    }
  });

  test(`Skipped channels split differently, ${kind}`, async () => {
    // _F is in the third channel of both runs, after SKIP_2 or two SKIP_1.
    const mesh = twoCubes(() => [7, 7, 1], () => [8, 8, 2]);
    const {primitives: [a, b]} = await writeRuns(
        mesh,
        [['POSITION', 'SKIP_2', '_F'], ['POSITION', 'SKIP_1', 'SKIP_1', '_F']],
        {_F: 1}, EXT_mesh_manifold);
    expect(a.getAttribute('_F') === b.getAttribute('_F')).toBe(true);
    expect(values(a, '_F')).toEqual(['[1]']);
    expect(values(b, '_F')).toEqual(['[2]']);
  });

  test(`An attribute of two widths is still rejected, ${kind}`, () => {
    const mesh = twoCubes(() => [1, 0, 0], () => [2, 0, 0]);
    const properties = new Map<number, Properties>([
      [
        1, {
          material: null,
          attributes: ['POSITION', '_F'],
          attributeWidths: {_F: 1}
        }
      ],
      [
        2, {
          material: null,
          attributes: ['POSITION', '_F'],
          attributeWidths: {_F: 3}
        }
      ],
    ]);
    expect(() => writeMesh(new Document(), mesh, properties, EXT_mesh_manifold))
        .toThrowError(
            'Attribute _F has 1 channel in one run and 3 in another.');
  });
}

test(
    'Runs sharing a vertex must agree on an attribute in other channels',
    async () => {
      // Two triangles of a square that share vertices 1 and 2. _F has one
      // channel after a TEXCOORD_0 in one run, and is first in the other.
      const square = (a: number[], b: number[]) => ({
        numProp: 6,
        numVert: 4,
        vertProperties: new Float32Array([
          [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]
        ].flatMap((position, v) => [...position, b[v], 0, a[v]])),
        triVerts: new Uint32Array([0, 1, 2, 1, 3, 2]),
        runIndex: new Uint32Array([0, 3, 6]),
        runOriginalID: new Uint32Array([1, 2])
      } as unknown as ManifoldMesh);
      const layouts: Properties['attributes'][] =
          [['POSITION', 'TEXCOORD_0', '_F'], ['POSITION', '_F', 'SKIP_2']];

      const agree =
          await writeRuns(square([5, 6, 7, 0], [0, 6, 7, 8]), layouts, {_F: 1});
      const [a, b] = agree.primitives;
      expect(a.getAttribute('_F') === b.getAttribute('_F')).toBe(true);

      const differ = square([5, 6, 7, 0], [0, 9, 7, 8]);
      const properties = new Map<number, Properties>(layouts.map(
          (attributes, run) =>
              [run + 1,
               {material: null, attributes, attributeWidths: {_F: 1}}]));
      expect(() => writeMesh(new Document(), differ, properties))
          .toThrowError(
              'Attribute _F is in channel 2 of one run and channel 0 of another, which share vertex 1 with different values there.');
    });
