// Copyright 2026 The Manifold Authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//      http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import {Accessor, Document, type vec3, WebIO} from '@gltf-transform/core';
import * as validator from 'gltf-validator';
import {mkdtemp, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {beforeAll, expect, test} from 'vitest';

import {fromArrayBuffer, importManifold, importModel} from './import-model.ts';
import {getManifoldModule} from './wasm.ts';

const format = {
  mimetype: 'model/gltf-binary'
};

// glTF coordinates are metres, Y up. Deliberately asymmetric dimensions
// and a translation distinguish double scaling and double rotation.
const positions = new Float32Array([
  0, 0, 0,   .01, 0, 0,   0, .02, 0,   .01, .02, 0,
  0, 0, .03, .01, 0, .03, 0, .02, .03, .01, .02, .03
]);
const indices = new Uint16Array([
  0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
  2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5
]);

async function makeGLB(groups: string[][]) {
  const doc = new Document();
  const buffer = doc.createBuffer();
  const primitive =
      doc.createPrimitive()
          .setAttribute(
              'POSITION',
              doc.createAccessor()
                  .setType(Accessor.Type.VEC3)
                  .setBuffer(buffer)
                  .setArray(positions))
          .setIndices(
              doc.createAccessor().setType('SCALAR').setBuffer(buffer).setArray(
                  indices));
  const mesh = doc.createMesh().addPrimitive(primitive);
  const names = [...new Set(groups.flat())].sort();
  const roots = new Map(names.map(
      (name, i) => [name, doc.createNode(name).setMesh(mesh).setTranslation([
        i * 0.1, 0.02, -0.04
      ])]));
  const scenes = groups.map((names, i) => {
    const scene = doc.createScene('scene-' + i);
    for (const name of names) scene.addChild(roots.get(name)!);
    return scene;
  });
  doc.getRoot().setDefaultScene(scenes[0]);
  const bytes = await new WebIO().writeBinary(doc);
  expect((await validator.validateBytes(bytes)).issues.numErrors).toBe(0);
  // Parse the serialized file, not just the builder. glTF explicitly allows
  // a root in several scenes; verify the fixture really has this shape.
  const source = await new WebIO().readBinary(bytes);
  for (const scene of source.getRoot().listScenes()) {
    const i = Number(scene.getName().split('-')[1]);
    expect(scene.listChildren().map(n => n.getName()).sort()).toEqual([
      ...groups[i]
    ].sort());
  }
  return {
    input: bytes.buffer.slice(
               bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as
        ArrayBuffer,
    names
  };
}

const fixtures: {name: string; groups: string[][]}[] = [
  {name: 'single scene single root control', groups: [['a']]},
  {name: 'single scene two roots control', groups: [['a', 'b']]},
  {name: 'disjoint scenes control', groups: [['a', 'b'], ['c']]},
  {name: 'single/single shared root', groups: [['a'], ['a']]},
  {name: 'single/multi shared root', groups: [['a'], ['a', 'b']]},
  {name: 'multi/single shared root', groups: [['a', 'b'], ['a']]},
  {name: 'multi/multi shared root', groups: [['a', 'b'], ['a', 'c']]}, {
    name: 'overlapping multi scenes',
    groups: [['a', 'b'], ['b', 'c'], ['a', 'c']]
  }
];

test.each(fixtures)(
    'imports $name with each root converted once', async ({groups}) => {
      const {input, names} = await makeGLB(groups);
      const doc = await fromArrayBuffer(input, format);
      const nodes = doc.getRoot().listNodes();
      for (const [i, name] of names.entries()) {
        const n = nodes.find(n => n.getName() === name)!;
        expect(n).toBeDefined();
        const m = n.getWorldMatrix();
        // e_x -> e_x, e_y -> e_z, e_z -> -e_y.
        const expected =
            [1000, 0, 0, 0, 0, 0, 1000, 0, 0, -1000, 0, 0, i * 100, 40, 20, 1];
        for (const [j, v] of expected.entries())
          expect(m[j], name + ' matrix component ' + j).toBeCloseTo(v, 5);
      }
      for (const [i, scene] of doc.getRoot().listScenes().entries()) {
        const members: string[] = [];
        for (const root of scene.listChildren())
          root.traverse(node => {
            if (node.getMesh()) members.push(node.getName());
          });
        expect(members.sort()).toEqual([...groups[i]].sort());
      }
    });

// A synthetic conversion parent must not change the model name selected from
// the file's sole authored node. Actual hierarchies must still use the source
// filename (if available), rather than choosing an arbitrary named node.
const namingFixtures = [
  {name: 'named shared root', groups: [['Part'], ['Part']], nodeName: 'Part'},
  {name: 'named single scene root', groups: [['Part']], nodeName: 'Part'},
  {name: 'unnamed shared root', groups: [[''], ['']]},
  {name: 'multi-node shared scene', groups: [['Part', 'Other'], ['Part']]},
  {name: 'multi-node single scene', groups: [['Part', 'Other']]}
];

for (const kind of ['ArrayBuffer', 'File', 'path']) {
  test.each(namingFixtures)(
      'names $name from ' + kind, async ({groups, nodeName}) => {
        const {input} = await makeGLB(groups);
        if (kind === 'ArrayBuffer') {
          expect((await importModel(input, format)).name).toBe(nodeName);
        } else if (kind === 'File') {
          const file = new File([input], 'source.glb', {type: format.mimetype});
          expect((await importModel(file, format)).name).toBe(nodeName);
        } else {
          const directory =
              await mkdtemp(join(tmpdir(), 'manifold-model-name-'));
          try {
            const filename = join(directory, 'source.glb');
            await writeFile(filename, new Uint8Array(input));
            expect((await importModel(filename)).name)
                .toBe(nodeName ?? 'source.glb');
          } finally {
            await rm(directory, {recursive: true, force: true});
          }
        }
      });
}

beforeAll(async () => await getManifoldModule());

test.each(fixtures)('imports $name into solid geometry', async ({groups}) => {
  const {input, names} = await makeGLB(groups);
  const model = await importManifold(input, format);
  const bounds = model.boundingBox(),
        max: vec3 = [(names.length - 1) * 100 + 10, 40, 40];
  const min: vec3 = [0, 10, 20];
  for (let i = 0; i < 3; i++) {
    expect(bounds.min[i]).toBeCloseTo(min[i], 3);
    expect(bounds.max[i]).toBeCloseTo(max[i], 3);
  }
  // Shared scene membership is no additional physical object.
  expect(model.volume()).toBeCloseTo(names.length * 10 * 20 * 30, 1);
  expect(model.decompose().length).toBe(names.length);
});

// The shared wrapper must leave the node's local transform intact. Animation
// channels address that node, not a separately converted copy in each scene.
test(
    'shared conversion parent preserves animated local coordinates',
    async () => {
      const doc = new Document();
      const buffer = doc.createBuffer();
      const node = doc.createNode('animated');
      doc.createScene('first').addChild(node);
      doc.createScene('second').addChild(node);
      const child = doc.createNode('child').setTranslation([0.01, 0.02, 0.03]);
      node.addChild(child);
      const input =
          doc.createAccessor().setBuffer(buffer).setType('SCALAR').setArray(
              new Float32Array([0, 1]));
      const output =
          doc.createAccessor().setBuffer(buffer).setType('VEC3').setArray(
              new Float32Array([0, 0, 0, 0.1, 0.2, 0.3]));
      const sampler =
          doc.createAnimationSampler().setInput(input).setOutput(output);
      doc.createAnimation().addSampler(sampler).addChannel(
          doc.createAnimationChannel()
              .setSampler(sampler)
              .setTargetNode(node)
              .setTargetPath('translation'));
      const bytes = await new WebIO().writeBinary(doc);
      expect((await validator.validateBytes(bytes)).issues.numErrors).toBe(0);
      const converted = await fromArrayBuffer(
          bytes.buffer.slice(
              bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as
              ArrayBuffer,
          format);
      const [channel] = converted.getRoot().listAnimations()[0].listChannels();
      const target = channel.getTargetNode()!;
      expect(target.getName()).toBe('animated');
      expect(target.getTranslation()).toEqual([0, 0, 0]);
      const parent = target.getParentNode()!;
      expect(parent).toBeDefined();
      for (const scene of converted.getRoot().listScenes())
        expect(scene.listChildren()).toEqual([parent]);
      // Apply the last authored key locally, as a glTF animation player would.
      // The conversion belongs on the parent, so the animated position still
      // reaches the right millimetre coordinates with the Y-to-Z axis change.
      const last = Array.from(
          channel.getSampler()!.getOutput()!.getArray()!.slice(3, 6));
      target.setTranslation(last as vec3);
      const world = target.getWorldMatrix();
      expect(world[12]).toBeCloseTo(100, 3);
      expect(world[13]).toBeCloseTo(-300, 3);
      expect(world[14]).toBeCloseTo(200, 3);
    });
