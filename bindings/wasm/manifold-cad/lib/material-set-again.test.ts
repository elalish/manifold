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

import {afterEach, beforeAll, expect, test, vi} from 'vitest';

import {getMaterialByID, setMaterial, setMaterialByID} from './material.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => await wasm.getManifoldModule());
afterEach(() => {
  worker.cleanup();
  vi.unstubAllGlobals();
});

const header = `import {CrossSection, GLTFNode, Manifold, setMaterial}
    from 'manifold-cad/manifoldCAD';`;

// The material of each primitive in the exported document.
const materials = async (script: string) => {
  const doc = await worker.evaluate(header + script);
  return doc.getRoot().listMeshes().flatMap(
      mesh => mesh.listPrimitives().map(primitive => {
        const material = primitive.getMaterial()!;
        return {
          color: material.getBaseColorFactor().slice(0, 3),
          roughness: material.getRoughnessFactor(),
          colors: primitive.getAttribute('COLOR_0') !== null
        };
      }));
};

test('setMaterial() again keeps the settings it does not change', async () => {
  const [part] = await materials(`
    const red = setMaterial(Manifold.cube(5), {baseColorFactor: [1, 0, 0]});
    export default setMaterial(red.translate([1, 0, 0]), {roughness: 1});
  `);
  expect(part).toEqual({color: [1, 0, 0], roughness: 1, colors: false});
});

test('setMaterial() again keeps vertex colors', async () => {
  const [part] = await materials(`
    const colored = setMaterial(
        Manifold.cube(5).setProperties(3, (c) => c.fill(0.5)),
        {attributes: ['COLOR_0'], baseColorFactor: [1, 1, 1]});
    export default setMaterial(colored, {roughness: 1});
  `);
  expect(part).toEqual({color: [1, 1, 1], roughness: 1, colors: true});
});

test(
    'setMaterial() again keeps the settings of parts that share them',
    async () => {
      const parts = await materials(`
    const red = {baseColorFactor: [1, 0, 0]};
    const both = setMaterial(Manifold.cube(1), red).add(
        setMaterial(Manifold.cube(1).translate([3, 0, 0]), red));
    export default setMaterial(both, {roughness: 1});
  `);
      expect(parts).toEqual([{color: [1, 0, 0], roughness: 1, colors: false}]);
    });

test('setMaterial() replaces the materials of different parts', async () => {
  const parts = await materials(`
    const red = setMaterial(Manifold.cube(5), {baseColorFactor: [1, 0, 0]});
    const blue = setMaterial(
        Manifold.cube(5).translate([6, 0, 0]),
        {baseColorFactor: [0, 0, 1], roughness: 0.7});
    export default setMaterial(red.add(blue), {baseColorFactor: [0, 1, 0]});
  `);
  expect(parts).toHaveLength(1);
  expect(parts[0].color).toEqual([0, 1, 0]);
  expect(parts[0].roughness).not.toBeCloseTo(0.7);
});

test('setMaterial() replaces a material it did not set', () => {
  const {Manifold} = wasm.getManifoldModuleSync()!;
  // Like the material of an imported model.
  const imported = Manifold.cube(5).asOriginal();
  setMaterialByID(
      imported.originalID(), {baseColorFactor: [1, 0, 0], roughness: 0.9});
  const replaced = setMaterial(imported, {baseColorFactor: [0, 0, 1]});
  expect(getMaterialByID(replaced.originalID())).toEqual({
    baseColorFactor: [0, 0, 1]
  });
});

test('setMaterial() on a CrossSection says what to use instead', () => {
  const {CrossSection} = wasm.getManifoldModuleSync()!;
  expect(() => setMaterial(CrossSection.circle(5) as any, {}))
      .toThrow(/put it in a CrossSectionGLTFNode/);
});

test.each([
  [
    'a plain part joined to a colored one', `
    const colored = Manifold.cube(5).setProperties(3, (c) => c.fill(0.5));
    const node = new GLTFNode();
    node.manifold = colored.add(Manifold.sphere(3).translate([6, 0, 0]));
    node.material = {attributes: ['COLOR_0']};
    export default node;`,
    true
  ],
  [
    'only colored parts', `
    const node = new GLTFNode();
    node.manifold = Manifold.cube(5).setProperties(3, (c) => c.fill(0.5));
    node.material = {attributes: ['COLOR_0']};
    export default node;`,
    false
  ],
  [
    'colors given with setMaterial()', `
    const colored = setMaterial(
        Manifold.cube(5).setProperties(3, (c) => c.fill(0.5)),
        {attributes: ['COLOR_0']});
    const node = new GLTFNode();
    node.manifold = colored.add(Manifold.sphere(3).translate([6, 0, 0]));
    export default node;`,
    false
  ],
])('warns about black parts with %s: %s', async (_, script, warns) => {
  const log = vi.fn();
  vi.stubGlobal('self', {console: {log}});
  await worker.evaluate(header + script);
  const warning = log.mock.calls.flat().find(
      line => typeof line === 'string' && line.includes('Warning:'));
  expect(warning !== undefined).toBe(warns);
  if (warns)
    expect(warning).toContain('render black, as their COLOR_0 is zero');
});
