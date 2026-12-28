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

import {expect, test} from 'vitest';

import {Manifold, Mesh, setMaterial} from './manifoldCAD.ts';
import {cleanup, evaluate} from './worker.ts';

test('Every Manifold has listAttributes()', () => {
  const cube = Manifold.cube();
  const colored = setMaterial(
      cube.setProperties(
          3, (color, position) => color.splice(0, 3, ...position)),
      {attributes: ['COLOR_0']});
  expect(colored.listAttributes()).toEqual([
    {name: 'COLOR_0', channel: 0, width: 3}
  ]);
  // Also on a Manifold built from a Mesh.
  const copy = new Manifold(new Mesh(colored.getMesh()));
  expect(copy.listAttributes()).toEqual(colored.listAttributes());
});

test('A script can list the attributes of a model', async () => {
  const code = `import {Manifold, setMaterial} from 'manifold-cad/manifoldCAD';
const normals = Manifold.cube().calculateNormals();
const named = setMaterial(normals, {attributes: ['NORMAL']});
const names = named.listAttributes().map(a => a.name + '@' + a.channel);
if (names.join() !== 'NORMAL@0') throw new Error(names.join());
export default named;`;
  await evaluate(code);
  cleanup();
});

test('A script can add an attribute to a model', async () => {
  const code = `import {Manifold, setMaterial} from 'manifold-cad/manifoldCAD';
const part = setMaterial(
    Manifold.sphere(10, 32).calculateNormals(), {attributes: ['NORMAL']});
const curved = part.calculateCurvature(-1, part.numProp());
export default setMaterial(curved, {
  attributes: [...part.listAttributes().map(a => a.name), '_MEAN_CURVATURE'],
});`;
  const doc = await evaluate(code);
  const [primitive] = doc.getRoot().listMeshes()[0].listPrimitives();
  expect(primitive.listSemantics().sort()).toEqual([
    'NORMAL', 'POSITION', '_MEAN_CURVATURE'
  ]);
  expect(primitive.getAttribute('_MEAN_CURVATURE')!.getType()).toBe('SCALAR');
  cleanup();
});

test('A script can edit an attribute by its listed channel', async () => {
  const code = `import {Manifold, setMaterial} from 'manifold-cad/manifoldCAD';
const part = setMaterial(
    Manifold.cube(10).setProperties(2, (prop, position) => {
      prop[0] = position[0];
      prop[1] = 20;
    }),
    {attributes: ['SKIP_1', '_TEMP_C']});
const temp = part.listAttributes().find(a => a.name === '_TEMP_C');
if (temp.channel !== 1) throw new Error('channel ' + temp.channel);
// setProperties() counts channels after the position, as listAttributes().
const warmer = part.setProperties(part.numProp(), (newProp, _, oldProp) => {
  newProp.splice(0, oldProp.length, ...oldProp);
  newProp[temp.channel] += 2;
});
// getMesh() starts each vertex with x, y, z.
const mesh = warmer.getMesh();
for (let vert = 0; vert < mesh.numVert; ++vert) {
  const start = vert * mesh.numProp;
  const value = mesh.vertProperties[start + 3 + temp.channel];
  if (value !== 22) throw new Error('value ' + value);
  if (mesh.vertProperties[start + 3] !== mesh.vertProperties[start]) {
    throw new Error('the position moved');
  }
}
export default setMaterial(warmer, {attributes: ['SKIP_1', '_TEMP_C']});`;
  const doc = await evaluate(code);
  const [primitive] = doc.getRoot().listMeshes()[0].listPrimitives();
  const temps = primitive.getAttribute('_TEMP_C')!.getArray()!;
  expect(new Set(temps)).toEqual(new Set([22]));
  cleanup();
});
