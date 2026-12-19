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

import {Accessor, Document, Primitive} from '@gltf-transform/core';
import type {Mesh as ManifoldMesh} from 'manifold-3d';
import {expect, test} from 'vitest';

import {fromArrayBuffer, readMesh, toArrayBuffer, writeMesh} from './gltf-io.ts';
import type {Attribute} from './gltf-io.ts';
import {EXTManifold} from './manifold-gltf.ts';

const vec3 = (doc: Document, values: number[]) =>
    doc.createAccessor()
        .setBuffer(doc.getRoot().listBuffers()[0])
        .setType(Accessor.Type.VEC3)
        .setArray(new Float32Array(values));

test('readMesh joins primitives around skipped ones', () => {
  const doc = new Document();
  doc.createBuffer();
  const mesh = doc.createMesh();
  // Indexed, with normals.
  mesh.addPrimitive(
      doc.createPrimitive()
          .setAttribute('POSITION', vec3(doc, [0, 0, 0, 1, 0, 0, 0, 1, 0]))
          .setAttribute('NORMAL', vec3(doc, [0, 0, 1, 0, 0, 1, 0, 0, 1]))
          .setIndices(doc.createAccessor()
                          .setType(Accessor.Type.SCALAR)
                          .setArray(new Uint16Array([2, 1, 0]))));
  // Points: skipped.
  mesh.addPrimitive(doc.createPrimitive()
                        .setMode(Primitive.Mode.POINTS)
                        .setAttribute('POSITION', vec3(doc, [9, 9, 9])));
  // Not indexed, without normals.
  mesh.addPrimitive(doc.createPrimitive().setAttribute(
      'POSITION', vec3(doc, [5, 0, 0, 6, 0, 0, 5, 1, 0])));

  const {mesh: out, runProperties} = readMesh(mesh)!;

  expect(out.numProp).toBe(6);
  expect(Array.from(out.triVerts)).toEqual([2, 1, 0, 3, 4, 5]);
  expect(Array.from(out.runIndex!)).toEqual([0, 3, 6]);
  expect(Array.from(out.runFlags!)).toEqual([0x02, 0x00]);
  expect(Array.from(out.vertProperties)).toEqual([
    0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1,
    5, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 5, 1, 0, 0, 0, 0
  ]);
  expect(runProperties.map((run) => run.attributes)).toEqual([
    ['POSITION', 'NORMAL'], ['POSITION', 'SKIP_3']
  ]);
});

test('readMesh rejects an attribute with more entries than POSITION', () => {
  const doc = new Document();
  doc.createBuffer();
  const mesh = doc.createMesh();
  mesh.addPrimitive(
      doc.createPrimitive()
          .setAttribute('POSITION', vec3(doc, [0, 0, 0, 1, 0, 0, 0, 1, 0]))
          .setAttribute('NORMAL', vec3(doc, Array(12).fill(1))));
  // Room for the extra entry, which must not be written here.
  mesh.addPrimitive(doc.createPrimitive().setAttribute(
      'POSITION', vec3(doc, [5, 0, 0, 6, 0, 0, 5, 1, 0])));

  expect(() => readMesh(mesh)).toThrow('more entries than POSITION');
});

test('readMesh keeps EXT_mesh_manifold runs and merges in order', async () => {
  const doc = new Document();
  const material = doc.createMaterial();
  // Two triangles sharing an edge, in separate runs. Vertices 3 and 4 are
  // copies of 1 and 2, so the second run carries the merges.
  const manifoldMesh = {
    numProp: 3,
    numVert: 6,
    vertProperties: new Float32Array(
        [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]),
    triVerts: new Uint32Array([0, 1, 2, 4, 3, 5]),
    runIndex: new Uint32Array([0, 3, 6]),
    runOriginalID: new Uint32Array([7, 8]),
    mergeFromVert: new Uint32Array([3, 4]),
    mergeToVert: new Uint32Array([1, 2])
  } as unknown as ManifoldMesh;
  const attributes = ['POSITION'] as Attribute[];
  const properties =
      new Map([[7, {material, attributes}], [8, {material, attributes}]]);

  writeMesh(doc, manifoldMesh, properties);
  // The extension fills in each primitive's indices as the file is written.
  const gltfMesh = (await fromArrayBuffer(await toArrayBuffer(doc)))
                       .getRoot()
                       .listMeshes()[0];
  expect(gltfMesh.getExtension('EXT_mesh_manifold')).not.toBeNull();
  expect(gltfMesh.listPrimitives().length).toBe(2);

  const {mesh: out} = readMesh(gltfMesh)!;

  expect(Array.from(out.triVerts)).toEqual([0, 1, 2, 4, 3, 5]);
  expect(Array.from(out.runIndex!)).toEqual([0, 3, 6]);
  expect(Array.from(out.vertProperties))
      .toEqual(Array.from(manifoldMesh.vertProperties));
  const merges =
      Array.from(out.mergeFromVert!, (from, i) => [from, out.mergeToVert![i]]);
  expect(merges.sort()).toEqual([[3, 1], [4, 2]]);
});

// A mesh with EXT_mesh_manifold and no merges.
function extMesh(doc: Document) {
  doc.createBuffer();
  return doc.createMesh().setExtension(
      'EXT_mesh_manifold',
      doc.createExtension(EXTManifold).createManifoldPrimitive());
}

test('readMesh reads EXT_mesh_manifold indices of any accessor type', () => {
  const doc = new Document();
  const mesh = extMesh(doc);
  const position = vec3(doc, Array.from({length: 18}, (_, i) => i));
  for (const triangle of [[0, 1, 2], [3, 4, 5]]) {
    // Indices should be SCALAR. As VEC3, the accessor's count is 1, not 3.
    mesh.addPrimitive(
        doc.createPrimitive()
            .setAttribute('POSITION', position)
            .setIndices(doc.createAccessor()
                            .setType(Accessor.Type.VEC3)
                            .setArray(new Uint16Array(triangle))));
  }

  const {mesh: out} = readMesh(mesh)!;

  expect(Array.from(out.triVerts)).toEqual([0, 1, 2, 3, 4, 5]);
  expect(Array.from(out.runIndex!)).toEqual([0, 3, 6]);
});

test('readMesh sizes EXT_mesh_manifold vertices without skipped ones', () => {
  const doc = new Document();
  const mesh = extMesh(doc);
  // Not indexed: skipped.
  mesh.addPrimitive(
      doc.createPrimitive().setAttribute('POSITION', vec3(doc, [9, 9, 9])));
  const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
  mesh.addPrimitive(doc.createPrimitive()
                        .setAttribute('POSITION', vec3(doc, positions))
                        .setIndices(doc.createAccessor()
                                        .setType(Accessor.Type.SCALAR)
                                        .setArray(new Uint16Array([0, 1, 2]))));

  const {mesh: out} = readMesh(mesh)!;

  expect(Array.from(out.vertProperties)).toEqual(positions);
  expect(Array.from(out.triVerts)).toEqual([0, 1, 2]);
});
