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
import {unzipSync} from 'fflate';
import {beforeAll, expect, suite, test} from 'vitest';

import {toArrayBuffer as toArrayBuffer3MF} from './export-3mf.ts';
import {toArrayBuffer} from './export-model.ts';
import {cloneSources} from './gltf-io.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => {
  await wasm.getManifoldModule();
});

const header =
    `import {CrossSection, CrossSectionGLTFNode, GLTFNode, Manifold, ` +
    `importModel, only, show} from 'manifold-cad/manifoldCAD';\n`;
const run = (code: string) => worker.evaluate(header + code);

const SHOW = [1, 0, 0, 0.25];
const GHOST = [0.5, 0.5, 0.5, 0.25];

const node = (doc: Document, name: string) =>
    doc.getRoot().listNodes().find(n => n.getName() === name) as Node;

const colors = (n: Node) => n.getMesh()!.listPrimitives().map(
    p => (p.getMaterial()?.getBaseColorFactor() ?? [
           1, 1, 1, 1
         ]).map(v => +v.toFixed(2)));

const debugNodes = (doc: Document) =>
    doc.getRoot().listNodes().filter(n => n.getName() === 'debug').length;

suite('show() and only() on nodes', () => {
  test('show() highlights a node and returns it', async () => {
    const doc = await run(`
const part = new GLTFNode();
part.name = 'part';
part.manifold = Manifold.cube(5);
const other = new GLTFNode();
other.name = 'other';
other.manifold = Manifold.sphere(3);
if (show(part) !== part) throw new Error('show() should return its node');
export default [part, other];`);
    const part = node(doc, 'part');
    expect(colors(part)).toEqual([SHOW]);
    expect(colors(node(doc, 'other'))).not.toEqual([SHOW]);
    // The highlighted mesh shares the original's geometry rather than copying
    // it, and nothing is drawn on top of it.
    const original = cloneSources.get(part.getMesh()!)!;
    expect(part.getMesh()!.listPrimitives()[0].getAttribute('POSITION'))
        .toBe(original.listPrimitives()[0].getAttribute('POSITION'));
    expect(debugNodes(doc)).toBe(0);
  });

  test('show() on a parent highlights everything below it', async () => {
    const doc = await run(`
const parent = new GLTFNode();
parent.name = 'parent';
const child = new GLTFNode(parent);
child.name = 'child';
child.manifold = Manifold.cube(5);
const grandchild = new GLTFNode(child);
grandchild.name = 'grandchild';
grandchild.manifold = Manifold.sphere(2);
const sibling = new GLTFNode();
sibling.name = 'sibling';
sibling.manifold = Manifold.cube(1);
show(parent);
export default [parent, sibling];`);
    expect(colors(node(doc, 'child'))).toEqual([SHOW]);
    expect(colors(node(doc, 'grandchild'))).toEqual([SHOW]);
    expect(colors(node(doc, 'sibling'))).not.toEqual([SHOW]);
  });

  test('only() keeps a node and ghosts everything else', async () => {
    const doc = await run(`
const part = new GLTFNode();
part.name = 'part';
part.manifold = Manifold.cube(5);
part.material = {baseColorFactor: [0, 0, 1]};
const child = new GLTFNode(part);
child.name = 'child';
child.manifold = Manifold.sphere(2);
child.material = {baseColorFactor: [0, 1, 0]};
const other = new GLTFNode();
other.name = 'other';
other.manifold = Manifold.cube(3);
only(part);
export default [part, other];`);
    expect(colors(node(doc, 'part'))).toEqual([[0, 0, 1, 1]]);
    expect(colors(node(doc, 'child'))).toEqual([[0, 1, 0, 1]]);
    expect(colors(node(doc, 'other'))).toEqual([GHOST]);
  });

  test(
      'show() on a CrossSection highlights it where it is displayed',
      async () => {
        const doc = await run(`
const outline = CrossSection.square(10);
const shown = new CrossSectionGLTFNode();
shown.name = 'shown';
shown.crossSection = outline;
const plain = new CrossSectionGLTFNode();
plain.name = 'plain';
plain.crossSection = CrossSection.circle(5);
show(outline);
export default [shown, plain];`);
        const shown = node(doc, 'shown');
        expect(colors(shown)).toEqual([SHOW]);
        // Flat, so visible from both sides like the CrossSection itself.
        expect(shown.getMesh()!.listPrimitives()[0]
                   .getMaterial()!.getDoubleSided())
            .toBe(true);
        expect(colors(node(doc, 'plain'))).not.toEqual([SHOW]);
      });

  test('only() ghosts other CrossSections and imported models', async () => {
    const source = await run(`
const a = new GLTFNode();
a.manifold = Manifold.cube(5);
export default a;`);
    const options = {mimetype: 'model/gltf-binary'};
    const bytes = [...new Uint8Array(await toArrayBuffer(source, options))];
    const doc = await run(`
const outline = new CrossSectionGLTFNode();
outline.name = 'outline';
outline.crossSection = CrossSection.square(10);
const other = new CrossSectionGLTFNode();
other.name = 'other';
other.crossSection = CrossSection.circle(5);
const model = await importModel(new Uint8Array(${
        JSON.stringify(bytes)}).buffer, ${JSON.stringify(options)});
model.name = 'model';
only(outline);
export default [outline, other, model];`);
    expect(colors(node(doc, 'outline'))).not.toEqual([GHOST]);
    expect(colors(node(doc, 'other'))).toEqual([GHOST]);
    // Flat, so still visible from both sides.
    expect(node(doc, 'other')
               .getMesh()!.listPrimitives()[0]
               .getMaterial()!.getDoubleSided())
        .toBe(true);
    const imported = doc.getRoot().listNodes().filter(
        n => n.getMesh() && !['outline', 'other'].includes(n.getName()));
    expect(imported.length).toBe(1);
    expect(colors(imported[0])).toEqual([GHOST]);
  });

  test('nodes sharing a Manifold only highlight the flagged one', async () => {
    // A cached mesh is reused for the second node, in either order.
    for (const order of ['[flagged, plain]', '[plain, flagged]']) {
      const doc = await run(`
const shape = Manifold.cube(5);
const flagged = new GLTFNode();
flagged.name = 'flagged';
flagged.manifold = shape;
const plain = new GLTFNode();
plain.name = 'plain';
plain.manifold = shape;
plain.translation = [10, 0, 0];
show(flagged);
export default ${order};`);
      expect(colors(node(doc, 'flagged'))).toEqual([SHOW]);
      expect(colors(node(doc, 'plain'))).not.toEqual([SHOW]);
    }
  });

  test('show() highlights every mesh of an imported model', async () => {
    const source = await run(`
const a = new GLTFNode();
a.manifold = Manifold.cube(5);
const b = new GLTFNode(a);
b.manifold = Manifold.sphere(2);
b.translation = [10, 0, 0];
export default a;`);
    const options = {mimetype: 'model/gltf-binary'};
    const bytes = [...new Uint8Array(await toArrayBuffer(source, options))];
    const doc = await run(`
const model = await importModel(new Uint8Array(${
        JSON.stringify(bytes)}).buffer, ${JSON.stringify(options)});
model.name = 'model';
show(model);
export default model;`);
    const meshes = doc.getRoot().listNodes().filter(n => n.getMesh());
    expect(meshes.length).toBe(2);
    for (const mesh of meshes) {
      expect(colors(mesh)).toEqual([SHOW]);
    }
  });

  test('3MF exports keep the real colors', async () => {
    const code = `
const part = new GLTFNode();
part.manifold = Manifold.cube(5);
part.material = {baseColorFactor: [0, 0, 1]};
const other = new GLTFNode();
other.manifold = Manifold.sphere(3);
other.translation = [10, 0, 0];
`;
    const model = async (flag: string) => {
      const doc = await run(code + flag + 'export default [part, other];');
      const files = unzipSync(new Uint8Array(await toArrayBuffer3MF(doc)));
      // Object IDs can differ, so compare without the numbers.
      return new TextDecoder()
          .decode(files['3D/3dmodel.model'])
          .replace(/\b(id|objectid|pid)="\d+"/g, '$1=""');
    };
    const plain = await model('');
    expect(await model('show(part);\n')).toBe(plain);
    expect(await model('only(part);\n')).toBe(plain);
  });

  test('reject what they cannot highlight', async () => {
    await expect(run('show(undefined); export default Manifold.cube(1);'))
        .rejects.toThrow(
            'show() needs a Manifold, CrossSection or GLTFNode, not undefined.');
    await expect(run('only(5); export default Manifold.cube(1);'))
        .rejects.toThrow(
            'only() needs a Manifold, CrossSection or GLTFNode, not number.');
  });

  test('a script can run again after flagging nodes', async () => {
    const code = `
const part = new GLTFNode();
part.name = 'part';
part.manifold = Manifold.cube(5);
show(part);
export default part;`;
    await run(code);
    const doc = await run(code);
    expect(colors(node(doc, 'part'))).toEqual([SHOW]);
    // Flags don't carry over to the next run.
    const next = await run(`
const part = new GLTFNode();
part.name = 'part';
part.manifold = Manifold.cube(5);
export default part;`);
    expect(colors(node(next, 'part'))).not.toEqual([SHOW]);
  });
});
