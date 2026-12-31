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

import {beforeAll, expect, test} from 'vitest';

import {toArrayBuffer} from './export-model.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => {
  await wasm.getManifoldModule();
});

test('parts of decompose() get no empty primitives', async () => {
  const doc = await worker.evaluate(`
import {Manifold} from 'manifold-cad/manifoldCAD';
const parts = [0, 10, 20].map(x => Manifold.cube(5).translate([x, 0, 0]));
export default Manifold.union(parts).decompose();`);
  const counts =
      doc.getRoot().listMeshes().map(mesh => mesh.listPrimitives().length);
  expect(counts).toEqual([1, 1, 1]);
  expect((await toArrayBuffer(doc, {extension: 'glb'})).byteLength)
      .toBeGreaterThan(0);
});

test('show() still draws an operand that left no triangles', async () => {
  const doc = await worker.evaluate(`
import {Manifold, show} from 'manifold-cad/manifoldCAD';
const apart = show(Manifold.cube(2).translate([20, 0, 0]));
export default Manifold.cube(5).subtract(apart);`);
  expect(doc.getRoot().listNodes().filter(n => n.getName() === 'debug').length)
      .toBe(1);
});
