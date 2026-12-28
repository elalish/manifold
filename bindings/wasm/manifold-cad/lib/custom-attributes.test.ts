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
import type {GLTF, TypedArray} from '@gltf-transform/core';
import * as validator from 'gltf-validator';
import type {Manifold} from 'manifold-3d';
import {afterEach, beforeAll, expect, test} from 'vitest';

import {fromArrayBuffer, readMesh, toArrayBuffer} from './gltf-io.ts';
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

// Per-vertex values of a unit cube's eight corners, as read back.
const values: Record<string, (v: number) => number[]> = {
  TEXCOORD_0: v => [v, 0],
  TEXCOORD_1: v => [0, v],
  COLOR_0: v => [v / 8, 0, 0],
  _TEMP_C: v => [10 * v + 0.5],
  _FOO: v => [v, -v, 2 * v],
  TEXCOORD_2: v => [v / 8, 1 - v / 8],
  COLOR_1: v => [30 * v, 255 - 30 * v, 7, 255].map(c => c / 255),
};

interface AttributeSource {
  type: GLTF.AccessorType;
  values: (numVert: number) => TypedArray;
  normalized?: boolean;
}

const perVertex = (f: (v: number) => number[]) => (numVert: number) =>
    new Float32Array(Array.from({length: numVert}, (_, v) => f(v)).flat());

/**
 * A unit cube whose vertices carry the given attributes, written as GLB.
 */
async function cubeGLB(attributes: Record<string, AttributeSource>) {
  const {Manifold} = getManifoldModuleSync()!;
  const cube = Manifold.cube();
  const source = cube.getMesh();
  cube.delete();

  const doc = new Document();
  const buffer = doc.createBuffer();
  const accessor = (type: GLTF.AccessorType, array: TypedArray) =>
      doc.createAccessor().setBuffer(buffer).setType(type).setArray(array);
  const primitive =
      doc.createPrimitive()
          .setAttribute(
              'POSITION',
              accessor(Accessor.Type.VEC3, source.vertProperties as TypedArray))
          .setIndices(
              accessor(Accessor.Type.SCALAR, source.triVerts as TypedArray));
  for (const [name, {type, values, normalized}] of Object.entries(attributes)) {
    primitive.setAttribute(
        name,
        accessor(type, values(source.numVert)).setNormalized(!!normalized));
  }
  const mesh = doc.createMesh().addPrimitive(primitive);
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  return await toArrayBuffer(doc);
}

const customAttributes: Record<string, AttributeSource> = {
  _TEMP_C: {type: Accessor.Type.SCALAR, values: perVertex(values._TEMP_C)},
  _FOO: {type: Accessor.Type.VEC3, values: perVertex(values._FOO)},
  TEXCOORD_2: {type: Accessor.Type.VEC2, values: perVertex(values.TEXCOORD_2)},
  COLOR_1: {
    type: Accessor.Type.VEC4,
    values: numVert => new Uint8Array(
        perVertex(v => values.COLOR_1(v).map(c => c * 255))(numVert)),
    normalized: true
  },
  // Neither a matrix nor an integer that is not normalized can be kept as a
  // float channel.
  _MATRIX: {
    type: Accessor.Type.MAT4,
    values: numVert => new Float32Array(16 * numVert)
  },
  _ID: {
    type: Accessor.Type.SCALAR,
    values: numVert =>
        new Uint16Array(Array.from({length: numVert}, (_, v) => v))
  },
};

const customCube = () => cubeGLB(customAttributes);

const customLayout = [
  {name: '_TEMP_C', channel: 0, width: 1},
  {name: '_FOO', channel: 1, width: 3},
  {name: 'TEXCOORD_2', channel: 4, width: 2},
  {name: 'COLOR_1', channel: 6, width: 4},
];

// glTF numbers TEXCOORD_n and COLOR_n sets from 0 without gaps, so a valid
// file with TEXCOORD_2 and COLOR_1 has the sets before them too.
const validCube = () => cubeGLB({
  TEXCOORD_0: {type: Accessor.Type.VEC2, values: perVertex(values.TEXCOORD_0)},
  TEXCOORD_1: {type: Accessor.Type.VEC2, values: perVertex(values.TEXCOORD_1)},
  COLOR_0: {type: Accessor.Type.VEC3, values: perVertex(values.COLOR_0)},
  ...customAttributes
});

const validLayout = [
  {name: 'TEXCOORD_0', channel: 0, width: 2},
  {name: 'TEXCOORD_1', channel: 2, width: 2},
  {name: 'COLOR_0', channel: 4, width: 3},
  ...customLayout.map(
      ({name, channel, width}) => ({name, channel: channel + 7, width})),
];

/**
 * Check the attribute values of every vertex of `manifold`, whose attributes
 * are laid out as `layout`. Each vertex comes from the cube vertex that has
 * its `_TEMP_C`, less `hotter`.
 */
function expectValues(
    manifold: Manifold, layout: typeof customLayout, hotter = 0) {
  const mesh = manifold.getMesh();
  const temp = layout.find(({name}) => name === '_TEMP_C')!.channel;
  const seen = new Set<number>();
  for (let vert = 0; vert < mesh.numVert; ++vert) {
    // Each channel counts after the position, which vertProperties starts
    // each vertex with.
    const at = (channel: number) =>
        mesh.vertProperties[vert * mesh.numProp + 3 + channel];
    const v = (at(temp) - hotter - 0.5) / 10;
    seen.add(v);
    for (const {name, channel, width} of layout) {
      const expected = values[name](v);
      if (name === '_TEMP_C') expected[0] += hotter;
      for (let i = 0; i < width; ++i) {
        expect(at(channel + i)).toBeCloseTo(expected[i], 5);
      }
    }
  }
  expect([...seen].sort()).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
}

test('importManifold keeps custom attributes and lists them', async () => {
  const part = await importManifold(await customCube(), {mimetype: glb});
  expect(listAttributes(part)).toEqual(customLayout);
  expect(part.numProp()).toBe(10);
  expect(part.getMesh().numProp).toBe(13);
  expectValues(part, customLayout);

  const valid = await importManifold(await validCube(), {mimetype: glb});
  expect(listAttributes(valid)).toEqual(validLayout);
  expectValues(valid, validLayout);
});

test('listAttributes keeps names after setProperties', async () => {
  const buffer = await customCube();
  const part = await importManifold(buffer, {mimetype: glb});
  // setProperties() counts channels after the position, as listAttributes()
  // does.
  const temp = customLayout[0].channel;
  const hotter = part.setProperties(part.numProp(), (newProp, _, oldProp) => {
    newProp.splice(0, oldProp.length, ...oldProp);
    newProp[temp] = oldProp[temp] + 100;
  });
  expect(listAttributes(hotter)).toEqual(customLayout);

  // Channels added after the named ones have no name.
  const wider =
      part.setProperties(part.numProp() + 2, (newProp, _, oldProp) => {
        newProp.splice(0, oldProp.length, ...oldProp);
      });
  expect(listAttributes(wider)).toEqual([
    ...customLayout,
    {name: 'SKIP_1', channel: 10, width: 1},
    {name: 'SKIP_1', channel: 11, width: 1},
  ]);

  // Fewer channels than the named ones cut the names off.
  const narrower = part.setProperties(2, () => {});
  expect(listAttributes(narrower)).toEqual([
    {name: '_TEMP_C', channel: 0, width: 1},
    {name: 'SKIP_1', channel: 1, width: 1},
  ]);
});

test('setMaterial keeps the imported layout and its widths', async () => {
  const buffer = await customCube();
  const part = await importManifold(buffer, {mimetype: glb});
  const red = setMaterial(part, {baseColorFactor: [1, 0, 0]});
  expect(listAttributes(red)).toEqual(customLayout);
});

test('listAttributes lists every channel of a plain manifold', () => {
  const {Manifold} = getManifoldModuleSync()!;
  const cube = Manifold.cube();
  expect(listAttributes(cube)).toEqual([]);
  const normals = cube.calculateNormals();
  expect(listAttributes(normals)).toEqual([
    {name: 'SKIP_1', channel: 0, width: 1},
    {name: 'SKIP_1', channel: 1, width: 1},
    {name: 'SKIP_1', channel: 2, width: 1},
  ]);
  cube.delete();
  normals.delete();
});

test('listAttributes keeps names on which the runs agree', async () => {
  const buffer = await customCube();
  const part = await importManifold(buffer, {mimetype: glb});
  const {Manifold} = getManifoldModuleSync()!;
  // A run without registered attributes leaves the names alone.
  const plain = Manifold.cube().translate(5, 0, 0);
  const both = part.add(plain);
  expect(listAttributes(both)).toEqual(customLayout);

  // Runs that name the same channel differently leave it unnamed.
  const scalar = (name: string) => ({
    [name]: {type: Accessor.Type.SCALAR, values: perVertex(v => [v])},
    TEXCOORD_2: customAttributes.TEXCOORD_2
  });
  const a = await importManifold(await cubeGLB(scalar('_A')), {mimetype: glb});
  const b = await importManifold(await cubeGLB(scalar('_B')), {mimetype: glb});
  const ab = a.add(b.translate(5, 0, 0));
  expect(listAttributes(a)).toEqual([
    {name: '_A', channel: 0, width: 1},
    {name: 'TEXCOORD_2', channel: 1, width: 2},
  ]);
  expect(listAttributes(ab)).toEqual([
    {name: 'SKIP_1', channel: 0, width: 1},
    {name: 'TEXCOORD_2', channel: 1, width: 2},
  ]);
  for (const m of [plain, both, ab]) m.delete();
});

/**
 * Export a manifold as GLB, as ManifoldCAD does.
 */
async function exportGLB(manifold: Manifold) {
  const node = new GLTFNode();
  node.manifold = manifold;
  return await toArrayBuffer(await GLTFNodesToGLTFDoc([node]));
}

test('Custom attributes survive an edit and an export', async () => {
  const part = await importManifold(await validCube(), {mimetype: glb});
  // setProperties() counts channels after the position, as listAttributes()
  // does.
  const temp = validLayout.find(({name}) => name === '_TEMP_C')!.channel;
  const hotter = part.setProperties(part.numProp(), (newProp, _, oldProp) => {
    newProp.splice(0, oldProp.length, ...oldProp);
    newProp[temp] = oldProp[temp] + 100;
  });
  const bytes = await exportGLB(hotter);
  expect(
      (await validator.validateBytes(new Uint8Array(bytes))).issues.numErrors)
      .toBe(0);

  // Each attribute is written under its own name, as floats.
  const doc = await fromArrayBuffer(bytes);
  const [primitive] = doc.getRoot().listMeshes()[0].listPrimitives();
  const types = Object.fromEntries(primitive.listSemantics().map(semantic => {
    const accessor = primitive.getAttribute(semantic)!;
    return [semantic, [accessor.getType(), accessor.getComponentType()]];
  }));
  const {FLOAT} = Accessor.ComponentType;
  expect(types).toEqual({
    POSITION: ['VEC3', FLOAT],
    TEXCOORD_0: ['VEC2', FLOAT],
    TEXCOORD_1: ['VEC2', FLOAT],
    COLOR_0: ['VEC3', FLOAT],
    _TEMP_C: ['SCALAR', FLOAT],
    _FOO: ['VEC3', FLOAT],
    TEXCOORD_2: ['VEC2', FLOAT],
    COLOR_1: ['VEC4', FLOAT],
  });

  // Read back, the names, channels and values are those of the edit.
  const again = await importManifold(bytes, {mimetype: glb});
  expect(listAttributes(again)).toEqual(validLayout);
  expectValues(again, validLayout, 100);
});

test('A file without custom attributes reads as before', () => {
  const doc = new Document();
  const buffer = doc.createBuffer();
  const accessor = (type: GLTF.AccessorType, array: TypedArray) =>
      doc.createAccessor().setBuffer(buffer).setType(type).setArray(array);
  const primitive =
      doc.createPrimitive()
          .setAttribute(
              'POSITION',
              accessor(
                  Accessor.Type.VEC3,
                  new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])))
          .setAttribute(
              'COLOR_0',
              accessor(
                  Accessor.Type.VEC4,
                  new Float32Array([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1])))
          .setAttribute(
              'TEXCOORD_0',
              accessor(
                  Accessor.Type.VEC2, new Float32Array([0, 0, 1, 0, 0, 1])))
          .setAttribute(
              'NORMAL',
              accessor(
                  Accessor.Type.VEC3,
                  new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1])))
          .setIndices(
              accessor(Accessor.Type.SCALAR, new Uint16Array([0, 1, 2])));
  const mesh = doc.createMesh().addPrimitive(primitive);

  const {mesh: out, runProperties} = readMesh(mesh)!;
  expect(out.numProp).toBe(11);
  expect(runProperties).toStrictEqual([{
    material: null,
    attributes: ['POSITION', 'NORMAL', 'TEXCOORD_0', 'COLOR_0'],
  }]);
  expect(Array.from(out.vertProperties)).toEqual([
    0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0,  //
    1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0,  //
    0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1,
  ]);
});

/**
 * A valid GLB of one cube whose node is moved by `translation` and turned by
 * the quaternion `rotation`. Every vertex has the normal +X and a scalar
 * `_T` of 10 times its index plus 0.5.
 */
async function movedCubeGLB(
    translation: [number, number, number],
    rotation: [number, number, number, number]) {
  const {Manifold} = getManifoldModuleSync()!;
  const cube = Manifold.cube();
  const source = cube.getMesh();
  cube.delete();

  const doc = new Document();
  const buffer = doc.createBuffer();
  const accessor = (type: GLTF.AccessorType, array: TypedArray) =>
      doc.createAccessor().setBuffer(buffer).setType(type).setArray(array);
  const primitive =
      doc.createPrimitive()
          .setAttribute(
              'POSITION',
              accessor(Accessor.Type.VEC3, source.vertProperties as TypedArray))
          .setAttribute(
              'NORMAL',
              accessor(
                  Accessor.Type.VEC3,
                  perVertex(() => [1, 0, 0])(source.numVert)))
          .setAttribute(
              '_T',
              accessor(
                  Accessor.Type.SCALAR,
                  perVertex(v => [10 * v + 0.5])(source.numVert)))
          .setIndices(
              accessor(Accessor.Type.SCALAR, source.triVerts as TypedArray));
  const mesh = doc.createMesh().addPrimitive(primitive);
  doc.createScene().addChild(doc.createNode()
                                 .setMesh(mesh)
                                 .setTranslation(translation)
                                 .setRotation(rotation));
  return {bytes: await toArrayBuffer(doc), source: source.vertProperties};
}

test('A moved node moves positions but keeps custom values', async () => {
  // A quarter turn about Z, then 10 along X: (x, y, z) -> (10 - y, x, z).
  // Import then turns glTF's Y-up metres into Z-up millimetres:
  // (x, y, z) -> 1000 (x, -z, y).
  const {bytes, source} =
      await movedCubeGLB([10, 0, 0], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  const {issues} = await validator.validateBytes(new Uint8Array(bytes));
  expect(issues.numErrors).toBe(0);

  const part = await importManifold(bytes, {mimetype: glb});
  expect(listAttributes(part)).toEqual([
    {name: 'NORMAL', channel: 0, width: 3},
    {name: '_T', channel: 3, width: 1},
  ]);
  const mesh = part.getMesh();
  const seen = new Set<number>();
  for (let vert = 0; vert < mesh.numVert; ++vert) {
    const at = (channel: number) =>
        mesh.vertProperties[vert * mesh.numProp + channel];
    // The scalar is the one written for this vertex, unchanged.
    const v = (at(6) - 0.5) / 10;
    expect(Number.isInteger(v)).toBe(true);
    seen.add(v);
    const [x, y, z] = source.slice(3 * v, 3 * v + 3);
    expect(at(0)).toBeCloseTo(1000 * (10 - y), 2);
    expect(at(1)).toBeCloseTo(-1000 * z, 2);
    expect(at(2)).toBeCloseTo(1000 * x, 2);
    // The normal +X turns with the node to +Y, then to +Z on import.
    [0, 0, 1].forEach((n, i) => expect(at(3 + i)).toBeCloseTo(n, 5));
  }
  expect([...seen].sort()).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
});

test('Custom values survive an export with a moved node', async () => {
  const {bytes} =
      await movedCubeGLB([10, 0, 0], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  const part = await importManifold(bytes, {mimetype: glb});
  const before = part.getMesh();

  // translate() and rotate() move the node, not the mesh: a quarter turn about
  // Z after 5 along X takes (x, y, z) to (-y, x + 5, z).
  const node = new GLTFNode();
  node.manifold = part;
  node.translate([5, 0, 0]).rotate([0, 0, 90]);
  const out = await toArrayBuffer(await GLTFNodesToGLTFDoc([node]));
  const {issues} = await validator.validateBytes(new Uint8Array(out));
  expect(issues.numErrors).toBe(0);
  const doc = await fromArrayBuffer(out);
  const meshNode = doc.getRoot().listNodes().find(n => n.getMesh())!;
  [0, 5, 0].forEach(
      (t, i) => expect(meshNode.getTranslation()[i]).toBeCloseTo(t, 9));
  const [primitive] = meshNode.getMesh()!.listPrimitives();
  const written = primitive.getAttribute('_T')!.getArray()!;
  expect([...new Set(written)].sort((a, b) => a - b)).toEqual([
    0.5, 10.5, 20.5, 30.5, 40.5, 50.5, 60.5, 70.5
  ]);

  const again = await importManifold(out, {mimetype: glb});
  expect(listAttributes(again)).toEqual(listAttributes(part));
  const after = again.getMesh();
  expect(after.numVert).toBe(before.numVert);
  const byValue = new Map<number, number>();
  for (let vert = 0; vert < before.numVert; ++vert) {
    byValue.set(before.vertProperties[vert * before.numProp + 6], vert);
  }
  expect(byValue.size).toBe(8);
  for (let vert = 0; vert < after.numVert; ++vert) {
    const at = (channel: number) =>
        after.vertProperties[vert * after.numProp + channel];
    const source = byValue.get(at(6));
    expect(source).toBeDefined();
    const [x, y, z] = before.vertProperties.slice(
        source! * before.numProp, source! * before.numProp + 3);
    expect(at(0)).toBeCloseTo(-y, 2);
    expect(at(1)).toBeCloseTo(x + 5, 2);
    expect(at(2)).toBeCloseTo(z, 2);
  }
});

test('setMaterial adds attributes that start with an underscore', async () => {
  const part = await importManifold(await validCube(), {mimetype: glb});
  const curved = part.calculateCurvature(-1, part.numProp());
  const named = setMaterial(curved, {
    attributes: [...listAttributes(part).map(a => a.name), '_MEAN_CURVATURE'],
  });
  const layout =
      [...validLayout, {name: '_MEAN_CURVATURE', channel: 17, width: 1}];
  expect(listAttributes(named)).toEqual(layout);
  // The channel listed is the one calculateCurvature() was given.
  expect(layout.at(-1)!.channel).toBe(part.numProp());
  expectValues(named, validLayout);

  // Imported widths, like the three channels of _FOO, are kept.
  const bytes = await exportGLB(named);
  expect(
      (await validator.validateBytes(new Uint8Array(bytes))).issues.numErrors)
      .toBe(0);
  const doc = await fromArrayBuffer(bytes);
  const [primitive] = doc.getRoot().listMeshes()[0].listPrimitives();
  expect(primitive.getAttribute('_FOO')!.getType()).toBe('VEC3');
  expect(primitive.getAttribute('_MEAN_CURVATURE')!.getType()).toBe('SCALAR');
  const again = await importManifold(bytes, {mimetype: glb});
  expect(listAttributes(again)).toEqual(layout);
});

test('A new attribute takes one channel', async () => {
  const {Manifold} = getManifoldModuleSync()!;
  const radius = 10;
  const sphere = Manifold.sphere(radius, 64);
  const curved = sphere.calculateCurvature(-1, 0);
  const named = setMaterial(curved, {attributes: ['_MEAN_CURVATURE']});
  expect(listAttributes(named)).toEqual([
    {name: '_MEAN_CURVATURE', channel: 0, width: 1}
  ]);

  const doc = await fromArrayBuffer(await exportGLB(named));
  const [primitive] = doc.getRoot().listMeshes()[0].listPrimitives();
  const curvature = primitive.getAttribute('_MEAN_CURVATURE')!;
  expect(curvature.getType()).toBe('SCALAR');
  // The mean curvature, the sum of the principal curvatures, of a sphere.
  for (const value of curvature.getArray()!) {
    expect(value).toBeCloseTo(2 / radius, 2);
  }
  sphere.delete();
  curved.delete();
});

test('setMaterial adds no other custom attributes', async () => {
  const {Manifold} = getManifoldModuleSync()!;
  const cube = Manifold.cube().setProperties(2, () => {});
  expect(() => setMaterial(cube, {attributes: ['TEXCOORD_2']}))
      .toThrowError('TEXCOORD_2 is not an attribute of this manifold');
  // One already there keeps its channels.
  const part = await importManifold(await validCube(), {mimetype: glb});
  const named = setMaterial(part, {attributes: ['SKIP_4', '_FOO']});
  expect(listAttributes(named)).toEqual([
    {name: 'SKIP_1', channel: 0, width: 1},
    {name: 'SKIP_1', channel: 1, width: 1},
    {name: 'SKIP_1', channel: 2, width: 1},
    {name: 'SKIP_1', channel: 3, width: 1},
    {name: '_FOO', channel: 4, width: 3},
    ...Array.from(
        {length: 10}, (_, i) => ({name: 'SKIP_1', channel: 7 + i, width: 1})),
  ]);
  cube.delete();
});

test('Runs with different attributes in the same channels', async () => {
  const {Manifold} = getManifoldModuleSync()!;
  const property = (value: number) => (prop: number[]) => {
    prop[0] = value;
  };
  const a = setMaterial(
      Manifold.cube().setProperties(1, property(1)), {attributes: ['_A']});
  const b = setMaterial(
      Manifold.cube().translate(5, 0, 0).setProperties(1, property(2)),
      {attributes: ['_B']});
  const ab = a.add(b);
  expect(listAttributes(ab)).toEqual([{name: 'SKIP_1', channel: 0, width: 1}]);

  const doc = await fromArrayBuffer(await exportGLB(ab));
  const primitives = doc.getRoot().listMeshes()[0].listPrimitives();
  const values = primitives.map(primitive => {
    const [name] =
        primitive.listSemantics().filter(semantic => semantic !== 'POSITION');
    const array = primitive.getAttribute(name)!.getArray()!;
    const used = Array.from(primitive.getIndices()!.getArray()!, i => array[i]);
    return [name, new Set(used)];
  });
  // Each run is written under its own name, with its own values.
  expect(values).toEqual([['_A', new Set([1])], ['_B', new Set([2])]]);
  ab.delete();
});
