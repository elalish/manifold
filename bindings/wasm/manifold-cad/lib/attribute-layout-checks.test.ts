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
    // The position comes first, then the alpha is the fourth channel.
    alphas.add(
        mesh.vertProperties[vert * mesh.numProp + 3 + color.channel + 3]);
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
      .toEqual({name: 'COLOR_0', channel: 4, width: 3});
});

/**
 * Export a manifold as GLB, as ManifoldCAD does.
 */
async function exportGLB(manifold: Manifold) {
  const node = new GLTFNode();
  node.manifold = manifold;
  return await toArrayBuffer(await GLTFNodesToGLTFDoc([node]));
}

/**
 * For each primitive of an exported file, its material's texture set, its
 * TEXCOORD_n and COLOR_n sets, and the type of `name` and its distinct values
 * at the vertices that the primitive uses.
 */
async function primitives(bytes: ArrayBuffer, name: string) {
  const doc = await fromArrayBuffer(bytes);
  return doc.getRoot().listMeshes()[0].listPrimitives().map(primitive => {
    const accessor = primitive.getAttribute(name)!;
    const used = new Set(primitive.getIndices()!.getArray());
    return {
      texCoord:
          primitive.getMaterial()?.getBaseColorTextureInfo()?.getTexCoord(),
      sets: primitive.listSemantics()
                .filter(semantic => /^(TEXCOORD|COLOR)_/.test(semantic))
                .sort(),
      type: accessor.getType(),
      values: [...new Set([...used].map(
          v => JSON.stringify(Array.from(accessor.getElement(v, [])))))]
    };
  });
}

const allSets =
    ['COLOR_0', 'COLOR_1', 'TEXCOORD_0', 'TEXCOORD_1', 'TEXCOORD_2'];

test('Each run keeps its values of a shared attribute', async () => {
  const bytes = await cubesGLB([
    {_FLOW: {width: 3, value: i => 100 + i}},
    {_FLOW: {width: 3, value: i => 200 + i}},
  ]);
  const out = await exportGLB(await importManifold(bytes, {mimetype: glb}));
  await expectValid(out);
  expect(await primitives(out, '_FLOW')).toEqual([
    {texCoord: 2, sets: allSets, type: 'VEC3', values: ['[100,101,102]']},
    {texCoord: 2, sets: allSets, type: 'VEC3', values: ['[200,201,202]']},
  ]);
});

test('COLOR_n of four channels is exported with its alpha', async () => {
  const out = await exportGLB(
      await importManifold(await cubesGLB(rgba), {mimetype: glb}));
  await expectValid(out);
  expect(await primitives(out, 'COLOR_1')).toEqual([
    {texCoord: 2, sets: allSets, type: 'VEC4', values: ['[0.5,0.375,0.25,1]']},
    {
      texCoord: 2,
      sets: allSets,
      type: 'VEC4',
      values: ['[0.375,0.25,0.125,0]']
    },
  ]);
});

test('An attribute in other channels of each run reads back', async () => {
  // _F comes before _X in one part, and after _Y in the other.
  const a = await importManifold(
      await cubesGLB([{
        _F: {width: 1, value: () => 1},
        _X: {width: 1, value: () => -1},
      }]),
      {mimetype: glb});
  const b = await importManifold(
      await cubesGLB([{
        _Y: {width: 1, value: () => -2},
        _F: {width: 1, value: () => 2},
      }]),
      {mimetype: glb});
  const out = await exportGLB(a.add(b.translate(5, 0, 0)));
  await expectValid(out);
  const again = await exportGLB(await importManifold(out, {mimetype: glb}));
  for (const bytes of [out, again]) {
    expect((await primitives(bytes, '_F')).map(({values}) => values)).toEqual([
      ['[1]'], ['[2]']
    ]);
    // EXT_mesh_manifold requires both primitives to use one _F accessor.
    const [a, b] = accessorIndices(bytes, '_F');
    expect(a).toBe(b);
  }
});

/**
 * For each primitive of the first mesh of a GLB, the index of the accessor that
 * its attribute `name` uses, read from the file's JSON.
 */
function accessorIndices(bytes: ArrayBuffer, name: string) {
  const view = new DataView(bytes);
  const json = JSON.parse(new TextDecoder().decode(
      new Uint8Array(bytes, 20, view.getUint32(12, true))));
  return json.meshes[0].primitives.map(
      (primitive: {attributes: Record<string, number>}) =>
          primitive.attributes[name]);
}

/**
 * Properties for runs 1 and 2 with these layouts, whose application-specific
 * attributes have one channel each.
 */
function runLayouts(
    layoutA: Properties['attributes'], layoutB: Properties['attributes']) {
  const properties = (attributes: Properties['attributes']): Properties => ({
    material: null,
    attributes,
    attributeWidths: Object.fromEntries(
        attributes.filter(name => name.startsWith('_')).map(name => [name, 1]))
  });
  return new Map([[1, properties(layoutA)], [2, properties(layoutB)]]);
}

/**
 * Write two runs of a manifold mesh with two channels after the position,
 * laid out as `layoutA` and `layoutB`, into a GLB, and read it back.
 */
async function writeRuns(
    manifoldMesh: ManifoldMesh, layoutA: Properties['attributes'],
    layoutB: Properties['attributes'], EXT_mesh_manifold = true) {
  const doc = new Document();
  const mesh = writeMesh(
      doc, manifoldMesh, runLayouts(layoutA, layoutB), EXT_mesh_manifold);
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  const bytes = await toArrayBuffer(doc);
  await expectValid(bytes);
  const [a, b] =
      (await fromArrayBuffer(bytes)).getRoot().listMeshes()[0].listPrimitives();
  return {bytes, a, b};
}

/**
 * The values of attribute `name` at the vertices `primitive` uses.
 */
function usedValues(primitive: Primitive, name: string) {
  const accessor = primitive.getAttribute(name)!;
  return Array.from(primitive.getIndices()!.getArray()!)
      .map(v => accessor.getScalar(v));
}

// Two closed unit cubes, 3 apart, as two runs with two channels after the
// position: the first cube has 1 and -1, the second -2 and 2.
const twoCubes = {
  numProp: 5,
  numVert: 16,
  vertProperties: new Float32Array([0, 1].flatMap(
      run => corners.flatMap(
          ([x, y, z]) => [x + 3 * run, y, z, ...(run ? [-2, 2] : [1, -1])]))),
  triVerts: new Uint32Array([...faces, ...faces.map(v => v + 8)]),
  runIndex: new Uint32Array([0, 36, 72]),
  runOriginalID: new Uint32Array([1, 2])
} as unknown as ManifoldMesh;

test('Runs share one accessor per attribute in any channel', async () => {
  // _F is the first channel of one run and the second of the other.
  const {bytes, a, b} = await writeRuns(
      twoCubes, ['POSITION', '_F', '_X'], ['POSITION', '_Y', '_F']);
  expect(a.getAttribute('_F') === b.getAttribute('_F')).toBe(true);
  const indices = accessorIndices(bytes, '_F');
  expect(indices[0]).toBe(indices[1]);
  expect(new Set(usedValues(a, '_F'))).toEqual(new Set([1]));
  expect(new Set(usedValues(b, '_F'))).toEqual(new Set([2]));
  expect(new Set(usedValues(a, '_X'))).toEqual(new Set([-1]));
  expect(new Set(usedValues(b, '_Y'))).toEqual(new Set([-2]));
  expect(a.getAttribute('_Y') === null).toBe(true);
  expect(b.getAttribute('_X') === null).toBe(true);

  // Read back, each vertex has the values of its own run.
  const {mesh, runProperties} =
      readMesh((await fromArrayBuffer(bytes)).getRoot().listMeshes()[0])!;
  expect(runProperties.map(({attributes}) => attributes)).toEqual([
    ['POSITION', '_F', '_X', 'SKIP_1'], ['POSITION', '_F', 'SKIP_1', '_Y']
  ]);
  const props = Array.from(mesh.vertProperties!);
  // Channels that a run skips are not checked.
  for (let vert = 0; vert < 16; ++vert) {
    const [f, x, y] = props.slice(6 * vert + 3, 6 * vert + 6);
    expect(vert < 8 ? [f, x] : [f, y]).toEqual(vert < 8 ? [1, -1] : [2, -2]);
  }

  // With the same layout in both runs, as before, there is one accessor too.
  const same = await writeRuns(
      twoCubes, ['POSITION', '_F', '_X'], ['POSITION', '_F', '_X']);
  expect(same.a.getAttribute('_F') === same.b.getAttribute('_F')).toBe(true);
  expect(new Set(usedValues(same.b, '_F'))).toEqual(new Set([-2]));
});

test('A plain mesh shares accessors across channels too', async () => {
  const {a, b} = await writeRuns(
      twoCubes, ['POSITION', '_F', '_X'], ['POSITION', '_Y', '_F'], false);
  expect(a.getAttribute('_F') === b.getAttribute('_F')).toBe(true);
  expect(new Set(usedValues(a, '_F'))).toEqual(new Set([1]));
  expect(new Set(usedValues(b, '_F'))).toEqual(new Set([2]));
});

/**
 * Two triangles of a square that share vertices 1 and 2, as two runs whose
 * vertices have two channels after the position, `first` and `second`.
 */
function twoTriangles(first: number[], second: number[]) {
  const positions = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]];
  return {
    numProp: 5,
    numVert: 4,
    vertProperties: new Float32Array(
        positions.flatMap((position, v) => [...position, first[v], second[v]])),
    triVerts: new Uint32Array([0, 1, 2, 1, 3, 2]),
    runIndex: new Uint32Array([0, 3, 6]),
    runOriginalID: new Uint32Array([1, 2])
  } as unknown as ManifoldMesh;
}

test('Runs that share a vertex must agree on its values', async () => {
  const layoutA: Properties['attributes'] = ['POSITION', '_F', 'SKIP_1'];
  const layoutB: Properties['attributes'] = ['POSITION', 'SKIP_1', '_F'];

  // The shared vertices 1 and 2 have the same _F in both channels.
  const agree = twoTriangles([5, 6, 7, 0], [0, 6, 7, 8]);
  const {a, b} = await writeRuns(agree, layoutA, layoutB);
  expect(a.getAttribute('_F') === b.getAttribute('_F')).toBe(true);
  expect(usedValues(a, '_F')).toEqual([5, 6, 7]);
  expect(usedValues(b, '_F')).toEqual([6, 8, 7]);

  // Here they differ at vertex 1, which one accessor cannot hold.
  const differ = twoTriangles([5, 6, 7, 0], [0, 9, 7, 8]);
  expect(() => writeMesh(new Document(), differ, runLayouts(layoutA, layoutB)))
      .toThrowError(
          'Attribute _F is in channel 0 of one run and channel 1 of another, which share vertex 1 with different values there.');

  // A plain mesh gives each channel its own accessor instead.
  const plain = await writeRuns(differ, layoutA, layoutB, false);
  expect(plain.a.getAttribute('_F') === plain.b.getAttribute('_F')).toBe(false);
  expect(usedValues(plain.a, '_F')).toEqual([5, 6, 7]);
  expect(usedValues(plain.b, '_F')).toEqual([9, 8, 7]);
});

test('writeMesh rejects an attribute of two widths', () => {
  const manifoldMesh = {
    ...twoCubes,
    numProp: 7,
    vertProperties: new Float32Array(16 * 7)
  };
  expect(() => writeMesh(new Document(), manifoldMesh as ManifoldMesh, new Map([
                           [
                             1, {
                               material: null,
                               attributes: ['POSITION', '_F', 'SKIP_3'],
                               attributeWidths: {_F: 1}
                             }
                           ],
                           [
                             2, {
                               material: null,
                               attributes: ['POSITION', 'SKIP_1', '_F'],
                               attributeWidths: {_F: 3}
                             }
                           ],
                         ])))
      .toThrowError(
          'Attribute _F has 1 channel in one run and 3 in another. Only one width per attribute can be written.');
});

/**
 * Write a square of two triangles whose vertices have one channel after the
 * position, then two more, with the attributes in `layout`.
 */
function writeSquare(layout: Omit<Properties, 'material'>) {
  const doc = new Document();
  const manifoldMesh = {
    numProp: 6,
    numVert: 4,
    vertProperties: new Float32Array([
      0, 0, 0, 1, 10, 11,  //
      1, 0, 0, 2, 20, 21,  //
      0, 1, 0, 3, 30, 31,  //
      1, 1, 0, 4, 40, 41,
    ]),
    triVerts: new Uint32Array([0, 1, 2, 1, 3, 2]),
    runIndex: new Uint32Array([0, 6]),
    runOriginalID: new Uint32Array([1])
  } as unknown as ManifoldMesh;
  const properties = new Map([[1, {material: null, ...layout}]]);
  return writeMesh(doc, manifoldMesh, properties, false);
}

test('writeMesh rejects an attribute named twice in one run', () => {
  expect(() => writeSquare({attributes: ['POSITION', '_T', '_T', 'SKIP_1']}))
      .toThrowError('Attribute _T is given more than once');
  expect(() => writeSquare({attributes: ['POSITION', 'SKIP_1', 'SKIP_1']}))
      .not.toThrow();
});

test('writeMesh rejects TEXCOORD_n and COLOR_n sets with gaps', () => {
  expect(() => writeSquare({
           attributes: ['POSITION', 'SKIP_1', 'TEXCOORD_2'],
           attributeWidths: {TEXCOORD_2: 2}
         }))
      .toThrowError('TEXCOORD_2 needs TEXCOORD_0');
  expect(() => writeSquare({
           attributes: ['POSITION', 'SKIP_1', 'COLOR_1'],
           attributeWidths: {COLOR_1: 2}
         }))
      .toThrowError('COLOR_1 needs COLOR_0');
  // Sets that attributeDefs lists are written as they were.
  expect(() => writeSquare({attributes: ['POSITION', 'SKIP_1', 'TEXCOORD_1']}))
      .not.toThrow();
});

test('setMaterial rejects TEXCOORD_n and COLOR_n sets with gaps', async () => {
  const part = await importManifold(
      await cubesGLB([{_FLOW: {width: 1, value: () => 100}}]), {mimetype: glb});
  expect(() => setMaterial(part, {attributes: ['TEXCOORD_2']}))
      .toThrowError('TEXCOORD_2 needs TEXCOORD_0');
  expect(() => setMaterial(part, {attributes: ['TEXCOORD_0', 'TEXCOORD_2']}))
      .toThrowError('TEXCOORD_2 needs TEXCOORD_1');
  expect(() => setMaterial(part, {attributes: ['COLOR_1']}))
      .toThrowError('COLOR_1 needs COLOR_0');
  expect(() => setMaterial(part, {attributes: ['TEXCOORD_1']}))
      .toThrowError('TEXCOORD_1 needs TEXCOORD_0');

  // With the sets before it, the layout is kept, and so is the texture set.
  const named = setMaterial(
      part, {attributes: ['TEXCOORD_0', 'TEXCOORD_1', 'TEXCOORD_2']});
  expect(listAttributes(named).slice(0, 3)).toEqual([
    {name: 'TEXCOORD_0', channel: 0, width: 2},
    {name: 'TEXCOORD_1', channel: 2, width: 2},
    {name: 'TEXCOORD_2', channel: 4, width: 2},
  ]);
  const out = await exportGLB(named);
  await expectValid(out);
  const doc = await fromArrayBuffer(out);
  const [primitive] = doc.getRoot().listMeshes()[0].listPrimitives();
  expect(primitive.listSemantics()).toEqual([
    'POSITION', 'TEXCOORD_0', 'TEXCOORD_1', 'TEXCOORD_2'
  ]);
});

test('setMaterial rejects an attribute named twice', async () => {
  const {Manifold} = getManifoldModuleSync()!;
  const cube = Manifold.cube().setProperties(2, prop => {
    prop[0] = 5;
    prop[1] = 7;
  });
  expect(() => setMaterial(cube, {attributes: ['_TEMP', '_TEMP']}))
      .toThrowError('Attribute _TEMP is given more than once');
  expect(() => setMaterial(cube, {attributes: ['TEXCOORD_0', 'TEXCOORD_0']}))
      .toThrowError('Attribute TEXCOORD_0 is given more than once');
  // SKIP_n may repeat.
  const skipped = setMaterial(cube, {attributes: ['SKIP_1', 'SKIP_1']});
  expect(listAttributes(skipped)).toHaveLength(2);

  // Different names in the same channel of different runs are fine.
  const temp = setMaterial(cube, {attributes: ['_TEMP', 'SKIP_1']});
  const heat = setMaterial(cube.translate(3, 0, 0), {attributes: ['_HEAT']});
  const out = await exportGLB(temp.add(heat));
  await expectValid(out);
  const doc = await fromArrayBuffer(out);
  expect(doc.getRoot().listMeshes()[0].listPrimitives().map(
             primitive => primitive.listSemantics()))
      .toEqual([['POSITION', '_TEMP'], ['POSITION', '_HEAT']]);
  cube.delete();
});

test('A GLTFNode material is checked on export', async () => {
  const {Manifold} = getManifoldModuleSync()!;
  const node = new GLTFNode();
  node.manifold = Manifold.cube().setProperties(2, () => {});
  node.material = {attributes: ['_TEMP', '_TEMP']};
  await expect(GLTFNodesToGLTFDoc([node]))
      .rejects.toThrowError('Attribute _TEMP is given more than once');
});
