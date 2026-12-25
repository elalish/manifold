// Copyright 2022-2025 The Manifold Authors.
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

import {strict as assert} from 'assert';
import {glob} from 'glob';
import {Mesh} from 'manifold-3d';
import * as fs from 'node:fs/promises';
import {resolve} from 'path';
import {afterEach, expect, suite, test, vi} from 'vitest';

import {gltfDocToManifold, importModel} from './import-model.ts';
import {cleanup, evaluate, exportBlobURL} from './worker.ts';

async function resolveExample(name: string) {
  const [filepath] = await glob(
      name.toLowerCase().replaceAll(' ', '-') + '.{ts,mjs,js}',
      {cwd: resolve(import.meta.dirname, '../examples/'), withFileTypes: true});
  if (!filepath) {
    throw new Error(`Could not find example '${name}'.`);
  }
  return filepath.fullpath()
}

async function roundTripExample(name: string) {
  const filename = await resolveExample(name);
  const code = await fs.readFile(filename, 'utf-8');
  const doc = await evaluate(code, {jsCDN: 'jsDelivr', filename});
  const glbURL = await exportBlobURL(doc, 'glb')
  cleanup();
  assert.ok(glbURL);

  const node = await importModel(glbURL, {mimetype: 'model/gltf-binary'});
  const document = node.document!;
  URL.revokeObjectURL(glbURL);

  return document;
}

async function runExample(name: string, firstMeshOnly: boolean = true) {
  const document = await roundTripExample(name);
  const firstMesh =
      document.getRoot().listNodes().find(node => !!node.getMesh());
  const manifold =
      await (firstMeshOnly ? gltfDocToManifold(document, firstMesh) :
                             gltfDocToManifold(document))

  if (manifold) {
    const volume = manifold.volume();
    const surfaceArea = manifold.surfaceArea();
    const genus = manifold.genus();
    cleanup();
    return {volume, surfaceArea, genus};
  }
  assert.ok(false);
}

// allow vitest to report progress after each test
// before going into heavy computation which blocks main thread
afterEach(async () => {await new Promise(resolve => setTimeout(resolve, 500))})

suite('Examples', () => {
  test('Intro', async () => {
    const result = await runExample('Intro');
    expect(result?.genus).to.equal(5, 'Genus');
    expect(result?.volume).to.be.closeTo(203164, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(62046, 1, 'Surface Area');
  });

  test('Auger', async () => {
    const result = await runExample('Auger');
    expect(result?.genus).to.equal(0, 'Genus');
    expect(result?.volume).to.be.closeTo(16842, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(10519, 1, 'Surface Area');
  });

  test('Tetrahedron Puzzle', async () => {
    const result = await runExample('Tetrahedron Puzzle');
    expect(result?.genus).to.equal(0, 'Genus');
    expect(result?.volume).to.be.closeTo(7240, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(3235, 1, 'Surface Area');
  });

  test('Rounded Frame', async () => {
    const result = await runExample('Rounded Frame');
    expect(result?.genus).to.equal(5, 'Genus');
    expect(result?.volume).to.be.closeTo(270807, 10, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(74599, 1, 'Surface Area');
  });

  test('Heart', async () => {
    const result = await runExample('Heart');
    expect(result?.genus).to.equal(0, 'Genus');
    expect(result?.volume).to.be.closeTo(282742, 10, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(22186, 1, 'Surface Area');
  });

  test('Scallop', async () => {
    const result = await runExample('Scallop');
    expect(result?.genus).to.equal(0, 'Genus');
    expect(result?.volume).to.be.closeTo(37300, 100, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(8270, 10, 'Surface Area');
  });

  test('Refine Before Warping', async () => {
    const document = await roundTripExample('Refine Before Warping');
    const posts = document.getRoot()
                      .listNodes()
                      .filter(node => node.getMesh())
                      .map(node => {
                        const post = gltfDocToManifold(document, node);
                        const {min, max} = post.boundingBox();
                        return {
                          x: min[0],
                          width: max[0] - min[0],
                          depth: max[1] - min[1],
                          triangles: post.numTri()
                        };
                      })
                      .sort((a, b) => a.x - b.x);
    cleanup();

    expect(posts.map(post => post.triangles)).toEqual([20, 1280, 1280]);
    const [coarse, faceted, rounded] = posts;
    expect(faceted.width - coarse.width).toBeCloseTo(16);
    expect(rounded.width).toBeCloseTo(faceted.width);
    // Linear refinement preserves the hexagon; smoothing rounds its sides.
    expect(faceted.depth).toBeCloseTo(coarse.depth);
    expect(rounded.depth).toBeGreaterThan(faceted.depth + 1);
  });

  test('Torus Knot', async () => {
    const result = await runExample('Torus Knot');
    expect(result?.genus).to.equal(1, 'Genus');
    expect(result?.volume).to.be.closeTo(20786, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(11177, 1, 'Surface Area');
  });

  test('Menger Sponge', async () => {
    const result = await runExample('Menger Sponge');
    expect(result?.genus).to.equal(729, 'Genus');
    expect(result?.volume).to.be.closeTo(203222, 10, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(130475, 10, 'Surface Area');
  });

  test('Stretchy Bracelet', async () => {
    const result = await runExample('Stretchy Bracelet');
    expect(result?.genus).to.equal(1, 'Genus');
    expect(result?.volume).to.be.closeTo(3992, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(22267, 1, 'Surface Area');
  });

  test('Gyroid Module', async () => {
    const result = await runExample('Gyroid Module');
    expect(result?.genus).to.equal(15, 'Genus');
    expect(result?.volume).to.be.closeTo(4175, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(5645, 1, 'Surface Area');
  });

  test('Involute Gear Library', async () => {
    const result = await runExample('Involute Gear Library');
    expect(result?.genus).to.equal(0, 'Genus');
    expect(result?.volume).to.be.closeTo(2185, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(1667, 1, 'Surface Area');
  });

  test('Gear Bearing', async () => {
    const result = await runExample('Gear Bearing');
    expect(result?.genus).to.equal(1, 'Genus');
    expect(result?.volume).to.be.closeTo(9074, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(7009, 1, 'Surface Area');
  });

  test('Voronoi', async () => {
    const result = await runExample('Voronoi');
    // This model is non-deterministic.
    // These values must be very conservative.
    expect(result?.genus).to.be.lessThan(-25, 'Genus');
    expect(result?.volume).to.be.greaterThan(5000, 'Volume');
    expect(result?.surfaceArea).to.be.greaterThan(10000, 'Surface Area');
  });

  test('Import Model', async () => {
    const filename = await resolveExample('Import Model');
    const code = await fs.readFile(filename, 'utf-8');
    const doc = await evaluate(code, {jsCDN: 'jsDelivr', filename});
    const glbURL = await exportBlobURL(doc, 'glb');
    cleanup();
    expect(glbURL).toBeTruthy();
  });

  test('Import Manifold', async () => {
    const result = await runExample('Import Manifold');
    expect(result?.genus).to.equal(3, 'Genus');
    // There are a 1e9 cubic millimeters in a cubic metre.
    // They add up fast.
    expect(result?.volume).to.be.closeTo(2.10e15, 1e13, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(1.67e11, 1e9, 'Surface Area');
  });

  test('Godel, Escher Bach', async () => {
    // The example downloads its font from GitHub, which can refuse with a 429.
    // Use the editor's copy of the same file.
    const name = 'orbitron-black-webfont.ttf';
    const font = await fs.readFile(resolve(
        import.meta.dirname, '../../examples/editor/public/fonts', name));
    const {fetch} = globalThis;
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    fetchSpy.mockImplementation(
        async (input, init) => String(input).endsWith(name) ?
            new Response(font) :
            fetch(input, init));
    const result = await runExample('Godel Escher Bach', false);
    fetchSpy.mockRestore();
    expect(result?.genus).to.equal(8, 'Genus');
    expect(result?.volume).to.be.closeTo(854805, 1, 'Volume');
    expect(result?.surfaceArea).to.be.closeTo(158946, 1, 'Surface Area');
  });
});
