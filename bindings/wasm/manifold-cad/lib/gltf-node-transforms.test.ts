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

import type {Document, Node} from '@gltf-transform/core';
import type {Manifold, ManifoldToplevel, Vec3} from 'manifold-3d';
import {beforeAll, expect, suite, test} from 'vitest';

import {GLTFNode} from './gltf-node.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

let module: ManifoldToplevel;
beforeAll(async () => {
  module = await wasm.getManifoldModule();
});

const header = `import {GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';\n`;

// Set every animated node to its pose at frame i.
function pose(doc: Document, frame: number) {
  for (const animation of doc.getRoot().listAnimations()) {
    for (const channel of animation.listChannels()) {
      const node = channel.getTargetNode();
      const path = channel.getTargetPath();
      if (!node || (path !== 'translation' && path !== 'rotation')) continue;
      const output = channel.getSampler()!.getOutput()!;
      const value = output.getElement(frame, []);
      if (path === 'translation') {
        node.setTranslation(value as Vec3);
      } else {
        node.setRotation(value as [number, number, number, number]);
      }
    }
  }
}

// Vertex positions of a named node, in world space.
function worldVertices(doc: Document, name: string): Vec3[] {
  const node =
      doc.getRoot().listNodes().find(n => n.getName() === name) as Node;
  // Leave out the export's root node, which converts millimetres to metres.
  let root = node;
  while (root.getParentNode()) root = root.getParentNode()!;
  const rootMatrix = root.getMatrix();
  root.setMatrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const m = node.getWorldMatrix();
  root.setMatrix(rootMatrix);
  const vertices: Vec3[] = [];
  for (const primitive of node.getMesh()!.listPrimitives()) {
    const position = primitive.getAttribute('POSITION')!;
    for (let i = 0; i < position.getCount(); ++i) {
      const [x, y, z] = position.getElement(i, []);
      vertices.push([
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
      ]);
    }
  }
  return vertices;
}

function expectSameVertices(actual: Vec3[], expected: Vec3[]) {
  expect(actual.length).toBeGreaterThan(0);
  for (const e of expected) {
    const nearest = Math.min(
        ...actual.map(a => Math.hypot(a[0] - e[0], a[1] - e[1], a[2] - e[2])));
    expect(nearest).toBeLessThan(1e-4);
  }
}

function vertices(manifold: Manifold): Vec3[] {
  const mesh = manifold.getMesh();
  const result: Vec3[] = [];
  for (let i = 0; i < mesh.numVert; ++i) {
    result.push(Array.from(mesh.position(i)) as Vec3);
  }
  return result;
}

suite('GLTFNode translate() and rotate()', () => {
  test('apply in order, after scale, rotation and translation', async () => {
    const doc = await worker.evaluate(header + `
const part = new GLTFNode();
part.name = 'part';
part.manifold = Manifold.tetrahedron().translate([1, 2, 3]);
part.scale = [2, 1, 0.5];
part.rotation = [10, 20, 30];
part.translation = [4, 5, 6];
part.rotate([0, 0, 90]).translate([10, 0, 0]).rotate([30, 0, 45]);
export default part;`);
    const expected = module.Manifold.tetrahedron()
                         .translate([1, 2, 3])
                         .scale([2, 1, 0.5])
                         .rotate([10, 20, 30])
                         .translate([4, 5, 6])
                         .rotate([0, 0, 90])
                         .translate([10, 0, 0])
                         .rotate([30, 0, 45]);
    expectSameVertices(worldVertices(doc, 'part'), vertices(expected));
    expect(doc.getRoot().listAnimations().length).toBe(0);
  });

  test('animate when any operation is a function of time', async () => {
    const doc = await worker.evaluate(header + `
const parent = new GLTFNode();
parent.translation = [0, 0, 7];
const part = new GLTFNode(parent);
part.name = 'part';
part.manifold = Manifold.tetrahedron().translate([1, 2, 3]);
part.rotation = [10, 20, 30];
part.rotate(t => [0, 0, 360 * t])
    .translate([10, 0, 0])
    .rotate(t => [30 * t, 0, 90 * t])
    .translate(t => [0, 0, 5 * t]);
export default parent;`);
    const frames = 31;  // One second at 30 FPS.
    for (const frame of [0, 7, 15, 22, 30]) {
      const t = frame / (frames - 1);
      pose(doc, frame);
      const expected = module.Manifold.tetrahedron()
                           .translate([1, 2, 3])
                           .rotate([10, 20, 30])
                           .rotate([0, 0, 360 * t])
                           .translate([10, 0, 0])
                           .rotate([30 * t, 0, 90 * t])
                           .translate([0, 0, 5 * t])
                           .translate([0, 0, 7]);
      expectSameVertices(worldVertices(doc, 'part'), vertices(expected));
    }
  });

  test('replace a carrier node for an orbit', async () => {
    // How the Gear Bearing example orbits its planets, with and without an
    // extra node.
    const doc = await worker.evaluate(header + `
const planet = Manifold.cylinder(2, 3, 3, 8).translate([1, 0, 0]);
const carrier = new GLTFNode();
carrier.rotation = t => [0, 0, 360 * t];
const before = new GLTFNode(carrier);
before.name = 'before';
before.manifold = planet;
before.rotation = t => [0, 0, -720 * t];
before.translation = [20, 0, 0];

const after = new GLTFNode();
after.name = 'after';
after.manifold = planet;
after.rotate(t => [0, 0, -720 * t])
    .translate([20, 0, 0])
    .rotate(t => [0, 0, 360 * t]);
export default [carrier, after];`);
    for (let frame = 0; frame <= 30; frame += 3) {
      pose(doc, frame);
      expectSameVertices(
          worldVertices(doc, 'after'), worldVertices(doc, 'before'));
    }
  });

  test('only write channels that change', async () => {
    const doc = await worker.evaluate(header + `
const part = new GLTFNode();
part.manifold = Manifold.cube(1);
part.translate([5, 0, 0]).translate(t => [0, 0, 10 * t]);
export default part;`);
    const paths = doc.getRoot().listAnimations().flatMap(
        a => a.listChannels().map(c => c.getTargetPath()));
    expect(paths).toEqual(['translation']);
  });

  test('clones keep their own operations', () => {
    const a = new GLTFNode();
    a.translate([1, 0, 0]);
    const b = a.clone();
    b.rotate([0, 0, 90]);
    expect(a.transforms.map(op => op.type)).toEqual(['translate']);
    expect(b.transforms.map(op => op.type)).toEqual(['translate', 'rotate']);
  });

  test('reject values that are not a Vec3 or a function', () => {
    const node = new GLTFNode();
    node.name = 'part';
    expect(() => node.translate([1, 2] as unknown as Vec3))
        .toThrow('Invalid GLTFNode "part".translate()');
    expect(() => node.rotate([0, NaN, 0])).toThrow('rotate()');
    expect(() => node.rotate('90' as unknown as Vec3)).toThrow(TypeError);
  });

  test('report a bad value from a function of time', async () => {
    await expect(worker.evaluate(header + `
const part = new GLTFNode();
part.name = 'part';
part.manifold = Manifold.cube(1);
part.rotate(t => [0, 0, t > 0.5 ? NaN : 0]);
export default part;`))
        .rejects.toThrow('Invalid GLTFNode "part".rotate()');
  });
});
