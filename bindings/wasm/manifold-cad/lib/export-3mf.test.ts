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

import * as GLTFTransform from '@gltf-transform/core';
import {unzipSync} from 'fflate';
import {afterEach, beforeAll, expect, suite, test} from 'vitest';

import {expectMeshesMatch, permute} from '../test/util.ts';

import type {Component3MF} from './export-3mf.ts';
import {exportFormats as exportFormats3MF, toArrayBuffer as toArrayBuffer3MF, toposort} from './export-3mf.ts';
import * as exportModel from './export-model.ts';
import {importManifold as importManifold3MF} from './import-model.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

suite('exportFormats', () => {
  test('contains a single 3mf format entry', () => {
    expect(exportFormats3MF).toHaveLength(1);
    expect(exportFormats3MF[0].extension).toBe('3mf');
    expect(exportFormats3MF[0].mimetype).toBe('model/3mf');
  });
});

suite('export-model integration', () => {
  test('supports 3mf extension and mimetype, rejects unknown', () => {
    expect(exportModel.supports('3mf', false)).toBe(true);
    expect(exportModel.supports('model/3mf', false)).toBe(true);
    expect(exportModel.supports('xyz', false)).toBe(false);
  });
});

suite('toArrayBuffer with empty document', () => {
  test(
      'output is a valid ZIP containing 3D/3dmodel.model and content types',
      async () => {
        const doc = new GLTFTransform.Document();
        const result = await toArrayBuffer3MF(doc);
        expect(result).toBeInstanceOf(ArrayBuffer);
        const bytes = new Uint8Array(result);
        // ZIP magic bytes
        expect(bytes[0]).toBe(0x50);  // 'P'
        expect(bytes[1]).toBe(0x4b);  // 'K'
        const files = unzipSync(bytes);
        expect(files['3D/3dmodel.model']).toBeDefined();
        expect(files['[Content_Types].xml']).toBeDefined();
      });
});

suite('toArrayBuffer header options', () => {
  test(
      'default header contains ManifoldCAD.org application and millimeter unit',
      async () => {
        const doc = new GLTFTransform.Document();
        const result = await toArrayBuffer3MF(doc);
        const files = unzipSync(new Uint8Array(result));
        const modelXml = new TextDecoder().decode(files['3D/3dmodel.model']);
        expect(modelXml).toContain('ManifoldCAD.org');
        expect(modelXml).toContain('millimeter');
      });

  test('custom title and unit appear in model XML', async () => {
    const doc = new GLTFTransform.Document();
    const result = await toArrayBuffer3MF(
        doc, {header: {title: 'MyTestModel', unit: 'inch'}});
    const files = unzipSync(new Uint8Array(result));
    const modelXml = new TextDecoder().decode(files['3D/3dmodel.model']);
    expect(modelXml).toContain('MyTestModel');
    expect(modelXml).toContain('inch');
  });
});

suite('toArrayBuffer with manifold models', () => {
  beforeAll(async () => await wasm.getManifoldModule());
  afterEach(async () => worker.cleanup());

  test(
      'cube: exports to valid 3MF and round-trips to correct geometry',
      async () => {
        const script = `import {Manifold} from 'manifold-3d/manifoldCAD';\n` +
            `export default Manifold.cube([100,100,100]);`;
        const doc = await worker.evaluate(script);
        const {Manifold} = wasm.getManifoldModuleSync()!;
        const sourceMesh = Manifold.cube([100, 100, 100]).getMesh();
        const result = await toArrayBuffer3MF(doc);
        expect(result).toBeInstanceOf(ArrayBuffer);
        expect(unzipSync(new Uint8Array(result))['3D/3dmodel.model'])
            .toBeDefined();

        const model = await importManifold3MF(result, {mimetype: 'model/3mf'});
        const roundTripMesh = model.getMesh();
        expectMeshesMatch(sourceMesh, roundTripMesh);

        expect(model.volume()).toBeCloseTo(100 * 100 * 100, 1);
        expect(model.genus()).toBe(0);
      });

  test(
      'sphere: exports to valid 3MF and round-trips to correct geometry',
      async () => {
        const script = `import {Manifold} from 'manifold-3d/manifoldCAD';\n` +
            `export default Manifold.sphere(10, 64);`;
        const doc = await worker.evaluate(script);
        const {Manifold} = wasm.getManifoldModuleSync()!;
        const sourceMesh = Manifold.sphere(10, 64).getMesh();
        const result = await toArrayBuffer3MF(doc);

        const model = await importManifold3MF(result, {mimetype: 'model/3mf'});
        const roundTripMesh = model.getMesh();
        expectMeshesMatch(sourceMesh, roundTripMesh);
      });

  test(
      'GLTFNode scene: dispatches correctly via extension and mimetype',
      async () => {
        const script =
            `import {Manifold, GLTFNode} from 'manifold-3d/manifoldCAD';\n` +
            `const node = new GLTFNode();\n` +
            `node.manifold = Manifold.cube([1,1,1]);\n` +
            `export default node;`;
        const doc = await worker.evaluate(script);

        const result = await toArrayBuffer3MF(doc);
        expect(result).toBeInstanceOf(ArrayBuffer);
        expect(unzipSync(new Uint8Array(result))['3D/3dmodel.model'])
            .toBeDefined();

        // Verify dispatch through export-model works for both identifiers.
        const byExt = await exportModel.toArrayBuffer(doc, {extension: '3mf'});
        const byMime =
            await exportModel.toArrayBuffer(doc, {mimetype: 'model/3mf'});
        expect(new Uint8Array(byExt)[0]).toBe(0x50);
        expect(new Uint8Array(byMime)[0]).toBe(0x50);
      });

  test.each(['show', 'only'])(
      '%s keeps the cutter in the preview but out of the 3MF', async debug => {
        const doc = await worker.evaluate(`
          import {GLTFNode, Manifold, ${debug}} from 'manifold-cad/manifoldCAD';
          const block = Manifold.cube(10);
          const cutter = Manifold.cube([4, 4, 14]).translate([3, 3, -2]);
          const part = new GLTFNode();
          part.name = 'debug';  // A real part can have this name too.
          part.manifold = block.subtract(${debug}(cutter));
          export default part;
        `);
        const result = await toArrayBuffer3MF(doc);
        expect(doc.getRoot().listMeshes()).toHaveLength(2);

        const files = unzipSync(new Uint8Array(result));
        const xml = new TextDecoder().decode(files['3D/3dmodel.model']);
        expect(xml.match(/<mesh\b/g)).toHaveLength(1);

        const model = await importManifold3MF(result, {mimetype: 'model/3mf'});
        expect(model.volume()).toBeCloseTo(840);
        expect(model.genus()).toBe(1);
      });

  test.each(['parent, child', 'child, parent'])(
      'shared-manifold instances preserve transforms in export order [%s]',
      async order => {
        const script =
            `import {Manifold, GLTFNode} from 'manifold-3d/manifoldCAD';\n` +
            `const shared = Manifold.cube([2,2,2]);\n` +
            `const parent = new GLTFNode();\n` +
            `parent.manifold = shared;\n` +
            `parent.translation = [7,0,0];\n` +
            `const child = new GLTFNode(parent);\n` +
            `child.manifold = shared;\n` +
            `child.translation = [5,0,0];\n` +
            `export default [${order}];`;
        const doc = await worker.evaluate(script);
        const result = await toArrayBuffer3MF(doc);
        const files = unzipSync(new Uint8Array(result));
        const modelXml = new TextDecoder().decode(files['3D/3dmodel.model']);
        expect(modelXml).toContain('<vertices>');
        expect(modelXml).toContain('<triangles>');
        expect(modelXml).toContain('<component');

        const model = await importManifold3MF(result, {mimetype: 'model/3mf'});
        expect(model.volume()).toBeCloseTo(16, 1);
        const {min, max} = model.boundingBox();
        expect(min[0]).toBeCloseTo(7);
        expect(max[0]).toBeCloseTo(14);
      });

  // glTF splits vertices where their properties differ, so these models have
  // more glTF vertices than Manifold vertices.  Their 3MF meshes must still
  // be closed, with one vertex per Manifold vertex.
  test.each([
    [
      'smooth normals',
      `Manifold.sphere(10, 32).scale([2, 1, 0.5]).calculateNormals(0, 40)`,
      `['NORMAL']`
    ],
    [
      'hard-edged normals',
      `Manifold.cylinder(10, 5, 5, 24).calculateNormals(0, 60)`, `['NORMAL']`
    ],
    [
      'vertex colors that differ across a seam',
      `Manifold.union(Manifold.cube(4).setProperties(3, c => c.fill(1)),
                      Manifold.cube(4).translate([4, 0, 0])
                          .setProperties(3, c => c.fill(0)))`,
      `['COLOR_0']`
    ],
  ])('%s: 3MF mesh is closed', async (_, manifold, attributes) => {
    const doc = await worker.evaluate(`
      import {GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';
      const node = new GLTFNode();
      node.manifold = ${manifold};
      node.material = {attributes: ${attributes}};
      export default node;
    `);
    const numVert = doc.getRoot()
                        .listMeshes()[0]
                        .listPrimitives()[0]
                        .getAttribute('POSITION')!.getCount();

    const result = await toArrayBuffer3MF(doc);
    const files = unzipSync(new Uint8Array(result));
    const xml = new TextDecoder().decode(files['3D/3dmodel.model']);
    const vertices = xml.match(/<vertex /g)!.length;
    expect(vertices).toBeLessThan(numVert);
    const triangles =
        [...xml.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"/g)].map(
            ([, ...v]) => v.map(Number));

    // Closed: every edge is used once in each direction.
    const edges = new Map<string, number>();
    for (const [a, b, c] of triangles) {
      expect(new Set([a, b, c]).size).toBe(3);
      for (const [i, j] of [[a, b], [b, c], [c, a]]) {
        edges.set(`${i},${j}`, (edges.get(`${i},${j}`) ?? 0) + 1);
      }
    }
    for (const [edge, uses] of edges) {
      const [i, j] = edge.split(',');
      expect(uses).toBe(1);
      expect(edges.get(`${j},${i}`)).toBe(1);
    }
    // Euler characteristic of a closed mesh: V - E + F = 2 - 2 * genus.
    const model = await importManifold3MF(result, {mimetype: 'model/3mf'});
    expect(vertices - edges.size / 2 + triangles.length)
        .toBe(2 - 2 * model.genus());
  });
});

suite('Sorts components topologically', () => {
  // Family 1.
  // child1 has multiple parents. parent2 has multiple children.
  const child1: Component3MF = {id: 'child1', children: []};
  const child2: Component3MF = {id: 'child2', children: []};
  const parent1:
      Component3MF = {id: 'parent1', children: [{objectID: 'child1'}]};
  const parent2: Component3MF = {
    id: 'parent2',
    children: [{objectID: 'child1'}, {objectID: 'child2'}]
  };
  const grandparent:
      Component3MF = {id: 'grandparent', children: [{objectID: 'parent1'}]};
  const family1 = [child1, child2, parent1, parent2, grandparent];

  // Family 2.
  const child3: Component3MF = {id: 'child3', children: []};
  const parent3:
      Component3MF = {id: 'parent3', children: [{objectID: 'child3'}]};

  // External reference, or no children.
  const mesh: Component3MF = {id: 'mesh', children: [{objectID: 'meshref'}]};
  const childless: Component3MF = {id: 'childless', children: []};

  test.for(permute(family1))(
      'Children precede parents (permutation %#)', (permutation) => {
        const sorted = toposort(permutation);
        expect(sorted).to.have.deep.members(permutation);
        expect(sorted.indexOf(child1)).to.be.lessThan(sorted.indexOf(parent1));
        expect(sorted.indexOf(child1)).to.be.lessThan(sorted.indexOf(parent2));
        expect(sorted.indexOf(child2)).to.be.lessThan(sorted.indexOf(parent2));
        expect(sorted.indexOf(parent1))
            .to.be.lessThan(sorted.indexOf(grandparent));
      });

  test.for(permute([child1, child3, parent1, parent3]))(
      'Two trees sort correctly (permutation %#)', (permutation) => {
        const sorted = toposort(permutation);
        expect(sorted).to.have.deep.members(permutation);
        expect(sorted.indexOf(child1)).to.be.lessThan(sorted.indexOf(parent1));
        expect(sorted.indexOf(child3)).to.be.lessThan(sorted.indexOf(parent3));
      });

  test.for(permute([child1, parent1, mesh, childless]))(
      'Childless nodes do not affect sort (permutation %#)', (permutation) => {
        const sorted = toposort(permutation);
        expect(sorted).to.have.deep.members(permutation);
        expect(sorted.indexOf(child1)).to.be.lessThan(sorted.indexOf(parent1));
      });
})

suite('toArrayBuffer with plain glTF meshes', () => {
  // A unit tetrahedron, as an imported model would have it: a plain glTF
  // mesh without the EXT_mesh_manifold extension.
  const tetrahedron = (doc: GLTFTransform.Document, mode: number) => {
    const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
    const {TRIANGLES} = GLTFTransform.Primitive.Mode;
    const indices = mode === TRIANGLES ?
        [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] :
        [2, 0, 1, 3];  // Strip covering two faces.
    const primitive =
        doc.createPrimitive()
            .setMode(mode as GLTFTransform.GLTF.MeshPrimitiveMode)
            .setAttribute(
                'POSITION',
                doc.createAccessor().setType('VEC3').setArray(
                    new Float32Array(positions)))
            .setIndices(doc.createAccessor().setType('SCALAR').setArray(
                new Uint32Array(indices)));
    return doc.createMesh().addPrimitive(primitive);
  };

  const exportDoc = async (doc: GLTFTransform.Document) => {
    const files = unzipSync(new Uint8Array(await toArrayBuffer3MF(doc)));
    const xml = new TextDecoder().decode(files['3D/3dmodel.model']);
    const objects = [...xml.matchAll(/<object[^>]*>[\s\S]*?<\/object>/g)].map(
        ([object]) => ({
          id: object.match(/id="(\d+)"/)![1],
          name: object.match(/name="([^"]*)"/)?.[1],
          triangles: object.match(/<triangle /g)?.length ?? 0,
          components: [...object.matchAll(/<component objectid="(\d+)"/g)].map(
              ([, id]) => id)
        }));
    const items =
        [...xml.matchAll(/<item objectid="(\d+)"/g)].map(([, id]) => id);
    return {objects, items};
  };

  test(
      'includes triangles of meshes without a manifold primitive', async () => {
        const doc = new GLTFTransform.Document();
        const {TRIANGLES, TRIANGLE_STRIP} = GLTFTransform.Primitive.Mode;
        doc.createScene().addChild(
            doc.createNode('imported').setMesh(tetrahedron(doc, TRIANGLES)));
        doc.createScene().addChild(
            doc.createNode('strip').setMesh(tetrahedron(doc, TRIANGLE_STRIP)));

        const {objects} = await exportDoc(doc);
        const meshes = objects.filter(object => object.triangles);
        expect(meshes.map(mesh => mesh.triangles).sort()).toEqual([2, 4]);
      });

  test('merges vertices that glTF splits at hard edges', async () => {
    // A unit cube with its own 4 vertices per face, as glTF exporters write
    // flat-shaded models, with half the faces in a second primitive.
    const faces = [
      [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
      [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
      [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
      [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
      [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
      [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
    ];
    const doc = new GLTFTransform.Document();
    const mesh = doc.createMesh();
    for (const half of [faces.slice(0, 3), faces.slice(3)]) {
      const positions = half.flat(2);
      const indices =
          half.flatMap((_, f) => [0, 1, 2, 0, 2, 3].map(i => 4 * f + i));
      mesh.addPrimitive(
          doc.createPrimitive()
              .setAttribute(
                  'POSITION',
                  doc.createAccessor().setType('VEC3').setArray(
                      new Float32Array(positions)))
              .setIndices(doc.createAccessor().setType('SCALAR').setArray(
                  new Uint32Array(indices))));
    }
    doc.createScene().addChild(doc.createNode('cube').setMesh(mesh));

    const files = unzipSync(new Uint8Array(await toArrayBuffer3MF(doc)));
    const xml = new TextDecoder().decode(files['3D/3dmodel.model']);
    expect(xml.match(/<vertex /g)).toHaveLength(8);
    const triangles =
        [...xml.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"/g)].map(
            ([, ...v]) => v.map(Number));
    expect(triangles).toHaveLength(12);

    // Closed: every edge is used once in each direction.
    const edges = new Map<string, number>();
    for (const [a, b, c] of triangles) {
      for (const [i, j] of [[a, b], [b, c], [c, a]]) {
        edges.set(`${i},${j}`, (edges.get(`${i},${j}`) ?? 0) + 1);
      }
    }
    for (const [edge, uses] of edges) {
      const [i, j] = edge.split(',');
      expect(uses).toBe(1);
      expect(edges.get(`${j},${i}`)).toBe(1);
    }
  });

  test('leaves out objects that end up empty', async () => {
    const doc = new GLTFTransform.Document();
    const {TRIANGLES, POINTS} = GLTFTransform.Primitive.Mode;
    const parent = doc.createNode('parent');
    parent.addChild(
        doc.createNode('solid').setMesh(tetrahedron(doc, TRIANGLES)));
    parent.addChild(doc.createNode('points').setMesh(tetrahedron(doc, POINTS)));
    // A flat triangle, like a CrossSection shown in 3D.
    const flat = doc.createPrimitive().setAttribute(
        'POSITION',
        doc.createAccessor().setType('VEC3').setArray(
            new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])));
    parent.addChild(
        doc.createNode('flat').setMesh(doc.createMesh().addPrimitive(flat)));
    const onlyPoints =
        doc.createNode('only points')
            .addChild(
                doc.createNode('points too').setMesh(tetrahedron(doc, POINTS)));
    doc.createScene().addChild(parent).addChild(onlyPoints);

    const {objects, items} = await exportDoc(doc);
    const ids = new Set(objects.map(object => object.id));
    // Every object has a mesh or components, and every reference resolves.
    for (const object of objects) {
      expect(object.triangles + object.components.length).toBeGreaterThan(0);
      for (const id of object.components) expect(ids.has(id)).toBe(true);
    }
    for (const id of items) expect(ids.has(id)).toBe(true);
    const names = objects.map(object => object.name);
    expect(names).toContain('solid');
    expect(names).not.toContain('points');
    expect(names).not.toContain('flat');
    expect(names).not.toContain('only points');
    expect(items).toHaveLength(1);
  });
});
