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

// A custom attribute that a primitive does not have reads as zeros at the
// vertices of that primitive, with EXT_mesh_manifold as in a plain mesh.

import {Document} from '@gltf-transform/core';
import type {GLTF, Mesh} from '@gltf-transform/core';
import * as validator from 'gltf-validator';
import type {Mesh as ManifoldMesh, MeshOptions} from 'manifold-3d';
import {afterEach, beforeAll, expect, test} from 'vitest';

import {fromArrayBuffer, readMesh, toArrayBuffer, writeMesh} from './gltf-io.ts';
import type {Properties} from './gltf-io.ts';
import {GLTFNode} from './gltf-node.ts';
import {cleanup as cleanupImport, importManifold} from './import-model.ts';
import {cleanup as cleanupMaterials, listAttributes, setMaterial} from './material.ts';
import {cleanup as cleanupScene, GLTFNodesToGLTFDoc} from './scene-builder.ts';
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

async function expectValid(bytes: ArrayBuffer) {
  const {issues} = await validator.validateBytes(new Uint8Array(bytes));
  expect(issues.numErrors).toBe(0);
}

const tetraCorners = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
const tetraFaces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];

// Three closed tetrahedra, 3 apart along x, as runs 1 to 3, with two channels
// after the position: vertex v has 10 + v and 100 + v.
const threeTetrahedra = {
  numProp: 5,
  numVert: 12,
  vertProperties: new Float32Array([0, 1, 2].flatMap(
      run => tetraCorners.flatMap(
          ([x, y, z],
           c) => [x + 3 * run, y, z, 10 + 4 * run + c, 100 + 4 * run + c]))),
  triVerts: new Uint32Array(
      [0, 1, 2].flatMap(run => tetraFaces.map(v => v + 4 * run))),
  runIndex: new Uint32Array([0, 12, 24, 36]),
  runOriginalID: new Uint32Array([1, 2, 3])
} as unknown as ManifoldMesh;

const cubeCorners = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
  [0, 1, 1]
];
const cubeFaces = [
  0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
  3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5
];
// The two triangles of the cube's x = 0 side, whose vertices 0, 3, 4 and 7
// the other ten triangles use as well.
const sideFaces = [0, 4, 7, 0, 7, 3];

// One closed unit cube as two runs, the x = 0 side and the rest, with one
// channel after the position: vertex v has 50 + v.
const splitCube = {
  numProp: 4,
  numVert: 8,
  vertProperties:
      new Float32Array(cubeCorners.flatMap((corner, v) => [...corner, 50 + v])),
  triVerts:
      new Uint32Array([...sideFaces, ...cubeFaces.slice(sideFaces.length)]),
  runIndex: new Uint32Array([0, 6, 36]),
  runOriginalID: new Uint32Array([1, 2])
} as unknown as ManifoldMesh;

/**
 * Write the positions of `manifoldMesh` as one glTF mesh with a primitive per
 * run, then give the primitives the float accessors of `attributes`: each
 * entry has the values at every vertex and the runs whose primitives use it.
 * The accessors span all vertices, as with EXT_mesh_manifold, so the values
 * at vertices of the other runs are only there to be ignored.
 */
async function writeRuns(
    manifoldMesh: ManifoldMesh, ext: boolean,
    attributes: Record<
        string, {type: GLTF.AccessorType, values: number[], runs: number[]}>) {
  const doc = new Document();
  const skip: Properties = {
    material: null,
    attributes: [
      'POSITION', ...Array<'SKIP_1'>(manifoldMesh.numProp - 3).fill('SKIP_1')
    ]
  };
  const mesh = writeMesh(
      doc, manifoldMesh,
      new Map(Array.from(manifoldMesh.runOriginalID, id => [id, skip])), ext);
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  const buffer = doc.getRoot().listBuffers()[0];
  const primitives = mesh.listPrimitives();
  for (const [name, {type, values, runs}] of Object.entries(attributes)) {
    const accessor =
        doc.createAccessor(name).setBuffer(buffer).setType(type).setArray(
            new Float32Array(values));
    for (const run of runs) primitives[run].setAttribute(name, accessor);
  }
  const bytes = await toArrayBuffer(doc);
  await expectValid(bytes);
  return bytes;
}

const meshOf = async (bytes: ArrayBuffer) =>
    (await fromArrayBuffer(bytes)).getRoot().listMeshes()[0];

/**
 * The values of `width` channels from `channel` at the vertices of run `run`,
 * in the order of the vertices.
 */
function runValues(
    {mesh}: {mesh: MeshOptions}, run: number, channel: number, width = 1) {
  const {numProp, vertProperties, triVerts, runIndex} = mesh;
  const verts =
      [...new Set(triVerts.slice(runIndex![run], runIndex![run + 1]))].sort(
          (a, b) => a - b);
  return verts.map(
      vert => Array.from(vertProperties.slice(
          numProp * vert + channel, numProp * vert + channel + width)));
}

const flat = (values: number[][]) => values.flat();

// Accessors that a writer may give these runs: one _FLOW accessor, which the
// first two tetrahedra use, holds _HUMID's values at the third one, and one
// _HUMID accessor, which the third uses, holds _FLOW's at the first two.
const leakingAccessors = {
  _FLOW: {
    type: 'SCALAR' as GLTF.AccessorType,
    values: [10, 11, 12, 13, 104, 105, 106, 107, 18, 19, 20, 21],
    runs: [0, 1]
  },
  _HUMID: {
    type: 'SCALAR' as GLTF.AccessorType,
    values: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    runs: [2]
  }
};

for (const ext of [true, false]) {
  const kind = ext ? 'EXT_mesh_manifold' : 'a plain mesh';

  test(`Absent custom attributes read as zeros, with ${kind}`, async () => {
    const mesh =
        await meshOf(await writeRuns(threeTetrahedra, ext, leakingAccessors));
    if (ext) {
      expect(mesh.getExtension('EXT_mesh_manifold')).not.toBeNull();
    }
    for (const attributes of [[], ['POSITION', '_FLOW', '_HUMID']]) {
      const read = readMesh(mesh, attributes as Properties['attributes'])!;
      expect(read.mesh.numProp).toBe(5);
      expect(read.runProperties.map(({attributes}) => attributes)).toEqual([
        ['POSITION', '_FLOW', 'SKIP_1'], ['POSITION', '_FLOW', 'SKIP_1'],
        ['POSITION', 'SKIP_1', '_HUMID']
      ]);
      expect(flat(runValues(read, 0, 3))).toEqual([10, 11, 12, 13]);
      expect(flat(runValues(read, 1, 3))).toEqual([104, 105, 106, 107]);
      expect(flat(runValues(read, 2, 3))).toEqual([0, 0, 0, 0]);
      expect(flat(runValues(read, 0, 4))).toEqual([0, 0, 0, 0]);
      expect(flat(runValues(read, 1, 4))).toEqual([0, 0, 0, 0]);
      expect(flat(runValues(read, 2, 4))).toEqual([18, 19, 20, 21]);
    }
  });

  test(`Imported manifolds hold the zeros, with ${kind}`, async () => {
    const bytes = await writeRuns(threeTetrahedra, ext, leakingAccessors);
    const part = await importManifold(bytes, {mimetype: glb});
    expect(listAttributes(part)).toEqual([
      {name: '_FLOW', channel: 3, width: 1},
      {name: '_HUMID', channel: 4, width: 1}
    ]);
    const {numProp, numVert, vertProperties} = part.getMesh();
    expect(numVert).toBe(12);
    // Millimetres after import; the tetrahedra start at x = 0, 3000, 6000.
    const values = [[], [], []] as number[][][];
    for (let vert = 0; vert < numVert; ++vert) {
      const start = numProp * vert;
      values[Math.round(vertProperties[start] / 3000)].push(
          [vertProperties[start + 3], vertProperties[start + 4]]);
    }
    const sorted = (list: number[][]) => list.map(pair => pair.join()).sort();
    expect(sorted(values[0])).toEqual(['10,0', '11,0', '12,0', '13,0']);
    expect(sorted(values[1])).toEqual(['104,0', '105,0', '106,0', '107,0']);
    expect(sorted(values[2])).toEqual(['0,18', '0,19', '0,20', '0,21']);
  });
}

test(
    'A vertex shared with a primitive that has the attribute keeps it',
    async () => {
      // _F's accessor has values at every vertex, but only the x = 0 side
      // has _F; the rest of the cube has _G. Vertices 0, 3, 4 and 7 are on
      // both.
      const attributes = {
        _F: {
          type: 'SCALAR' as GLTF.AccessorType,
          values: [50, 51, 52, 53, 54, 55, 56, 57],
          runs: [0]
        },
        _G: {
          type: 'SCALAR' as GLTF.AccessorType,
          values: [70, 71, 72, 73, 74, 75, 76, 77],
          runs: [1]
        }
      };
      const ext =
          readMesh(await meshOf(await writeRuns(splitCube, true, attributes)))!;
      expect(ext.mesh.numProp).toBe(5);
      // The x = 0 side's vertices keep _F, the others have zero; every
      // vertex keeps _G, which the rest of the cube uses at all of them.
      expect(runValues(ext, 1, 3)).toEqual([
        [50], [0], [0], [53], [54], [0], [0], [57]
      ]);
      expect(flat(runValues(ext, 1, 4))).toEqual(attributes._G.values);
      expect(flat(runValues(ext, 0, 3))).toEqual([50, 53, 54, 57]);

      // A plain mesh reads each primitive's vertices on their own, so there
      // the rest of the cube has zero _F at all its vertices.
      const plain = readMesh(
          await meshOf(await writeRuns(splitCube, false, attributes)))!;
      expect(flat(runValues(plain, 1, 3))).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
      expect(flat(runValues(plain, 0, 3))).toEqual([50, 53, 54, 57]);
      expect(flat(runValues(plain, 0, 4))).toEqual([0, 0, 0, 0]);
    });

test('Absent COLOR_0 keeps its accessor values, as before', async () => {
  // Only the first two tetrahedra have COLOR_0, but its accessor has values
  // at the third as well.
  const color = Array.from({length: 36}, (_, i) => (i % 9 + 1) / 10);
  const read = readMesh(await meshOf(await writeRuns(
      threeTetrahedra, true,
      {COLOR_0: {type: 'VEC3', values: color, runs: [0, 1]}})))!;
  expect(read.runProperties[2].attributes).toEqual(['POSITION', 'SKIP_3']);
  expect(flat(runValues(read, 2, 3, 3)))
      .toEqual(color.slice(24).map(x => Math.fround(x)));
});

/**
 * Write `manifoldMesh` with a primitive per run, laid out as `layouts`, whose
 * application-specific attributes have one channel each, and read it back.
 */
async function writeLayouts(
    manifoldMesh: ManifoldMesh, ext: boolean,
    layouts: Properties['attributes'][]) {
  const doc = new Document();
  const mesh = writeMesh(
      doc, manifoldMesh,
      new Map(
          layouts.map((attributes, run) => [manifoldMesh.runOriginalID[run], {
                        material: null,
                        attributes,
                        attributeWidths: Object.fromEntries(
                            attributes.filter(name => name.startsWith('_'))
                                .map(name => [name, 1]))
                      }])),
      ext);
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  const bytes = await toArrayBuffer(doc);
  await expectValid(bytes);
  return {bytes, mesh: await meshOf(bytes)};
}

/**
 * The values of the one-channel attribute `name` that each primitive of
 * `mesh` has, at the vertices that primitive uses, in the order of the
 * vertices, or null where the primitive does not have it.
 */
function primitiveValues(mesh: Mesh, name: string) {
  return mesh.listPrimitives().map(primitive => {
    const accessor = primitive.getAttribute(name);
    if (!accessor) return null;
    return [...new Set(primitive.getIndices()!.getArray()!)]
        .sort((a, b) => a - b)
        .map(vert => accessor.getScalar(vert));
  });
}

// The layouts that put _FLOW in the first channel of the first tetrahedron
// and in the second channel of the second one, and only _HUMID in the third.
const tetrahedraLayouts: Properties['attributes'][] = [
  ['POSITION', '_FLOW', 'SKIP_1'], ['POSITION', 'SKIP_1', '_FLOW'],
  ['POSITION', '_HUMID', 'SKIP_1']
];

for (const ext of [true, false]) {
  const kind = ext ? 'EXT_mesh_manifold' : 'a plain mesh';

  test(
      `writeMesh writes zeros where runs lack an attribute, with ${kind}`,
      async () => {
        const {bytes, mesh} =
            await writeLayouts(threeTetrahedra, ext, tetrahedraLayouts);
        const [a, b, c] = mesh.listPrimitives();
        const flow = a.getAttribute('_FLOW')!;
        expect(b.getAttribute('_FLOW') === flow).toBe(true);
        expect(c.getAttribute('_FLOW')).toBeNull();
        const humid = c.getAttribute('_HUMID')!;
        expect(a.getAttribute('_HUMID')).toBeNull();
        expect(b.getAttribute('_HUMID')).toBeNull();
        // Every vertex is in the accessors: the third tetrahedron's _FLOW
        // and the first two's _HUMID are zero, not the other attribute.
        expect(Array.from(flow.getArray()!)).toEqual([
          10, 11, 12, 13, 104, 105, 106, 107, 0, 0, 0, 0
        ]);
        expect(Array.from(humid.getArray()!)).toEqual([
          0, 0, 0, 0, 0, 0, 0, 0, 18, 19, 20, 21
        ]);

        const read = readMesh(mesh)!;
        expect(flat(runValues(read, 0, 3))).toEqual([10, 11, 12, 13]);
        expect(flat(runValues(read, 1, 3))).toEqual([104, 105, 106, 107]);
        expect(flat(runValues(read, 2, 3))).toEqual([0, 0, 0, 0]);
        expect(flat(runValues(read, 0, 4))).toEqual([0, 0, 0, 0]);
        expect(flat(runValues(read, 2, 4))).toEqual([18, 19, 20, 21]);

        const part = await importManifold(bytes, {mimetype: glb});
        const {numProp, numVert, vertProperties} = part.getMesh();
        const third =
            Array.from({length: numVert}, (_, vert) => vert)
                .filter(vert => vertProperties[numProp * vert] > 5000);
        expect(third.map(vert => vertProperties[numProp * vert + 3])).toEqual([
          0, 0, 0, 0
        ]);
      });
}

test(
    'writeMesh keeps a vertex shared with a run that has the attribute',
    async () => {
      const layouts: Properties['attributes'][] =
          [['POSITION', '_F'], ['POSITION', '_G']];
      for (const ext of [true, false]) {
        const {mesh} = await writeLayouts(splitCube, ext, layouts);
        const [side, rest] = mesh.listPrimitives();
        // The x = 0 side's vertices 0, 3, 4 and 7, which the rest of the
        // cube uses too, keep _F; the other vertices have zero.
        expect(Array.from(side.getAttribute('_F')!.getArray()!)).toEqual([
          50, 0, 0, 53, 54, 0, 0, 57
        ]);
        expect(Array.from(rest.getAttribute('_G')!.getArray()!)).toEqual([
          50, 51, 52, 53, 54, 55, 56, 57
        ]);
        expect(primitiveValues(mesh, '_F')).toEqual([[50, 53, 54, 57], null]);
      }

      // With EXT_mesh_manifold, each vertex is read once, with both.
      const {mesh} = await writeLayouts(splitCube, true, layouts);
      const read = readMesh(mesh)!;
      expect(runValues(read, 1, 3, 2)).toEqual([
        [50, 50], [0, 51], [0, 52], [53, 53], [54, 54], [0, 55], [0, 56],
        [57, 57]
      ]);
    });

for (const ext of [true, false]) {
  const kind = ext ? 'EXT_mesh_manifold' : 'a plain mesh';

  test(`Keeping the listed layout declares zeros, with ${kind}`, async () => {
    const {bytes} = await writeLayouts(threeTetrahedra, ext, tetrahedraLayouts);
    const part = await importManifold(bytes, {mimetype: glb});
    const names = listAttributes(part).map(({name}) => name);
    expect(names).toEqual(['_FLOW', '_HUMID']);

    // Without a new layout, each tetrahedron keeps its own attributes.
    const exported = async (manifold: typeof part) => {
      const node = new GLTFNode();
      node.manifold = manifold;
      const bytes = await toArrayBuffer(await GLTFNodesToGLTFDoc([node]));
      await expectValid(bytes);
      return await meshOf(bytes);
    };
    const kept = await exported(part);
    expect(kept.listPrimitives().map(
               primitive => primitive.listSemantics().sort()))
        .toEqual([
          ['POSITION', '_FLOW'], ['POSITION', '_FLOW'], ['POSITION', '_HUMID']
        ]);

    // With the listed layout, every tetrahedron has both, and those that did
    // not have one have zeros there.
    const merged = await exported(setMaterial(part, {attributes: names}));
    const [primitive] = merged.listPrimitives();
    expect(merged.listPrimitives().length).toBe(1);
    const position = primitive.getAttribute('POSITION')!;
    const values = [[], [], []] as string[][];
    for (const vert of new Set(primitive.getIndices()!.getArray()!)) {
      values[Math.round(position.getElement(vert, [])[0] / 3000)].push([
        primitive.getAttribute('_FLOW')!.getScalar(vert),
        primitive.getAttribute('_HUMID')!.getScalar(vert)
      ].join());
    }
    expect(values.map(list => list.sort())).toEqual([
      ['10,0', '11,0', '12,0', '13,0'], ['104,0', '105,0', '106,0', '107,0'],
      ['0,18', '0,19', '0,20', '0,21']
    ]);
  });
}
