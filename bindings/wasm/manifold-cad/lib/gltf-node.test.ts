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

import {Accessor, Document} from '@gltf-transform/core';
import type {Vec3} from 'manifold-3d';
import {afterEach, beforeAll, describe, expect, suite, test} from 'vitest';

import {equalsVec3Array, meshToVec3Array} from '../test/util.ts';

import {toArrayBuffer} from './export-model.ts';
import {fromArrayBuffer} from './gltf-io.ts';
import {anyToGLTFNodeList, BaseGLTFNode, CrossSectionGLTFNode, GLTFNode, GLTFNodeTracked, VisualizationGLTFNode} from './gltf-node.ts';
import * as importer from './import-model.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => await wasm.getManifoldModule());
afterEach(async () => worker.cleanup());

suite('Ensure manifold and glTF rotations match', () => {
  // Here's an asymmetric shape, and scripts that rotate it in 0-3 axes.
  const pts: Array<Vec3> =
      [[-1, 0, 0], [4, 0, 0], [0, -2, 0], [0, 3, 0], [0, 0, 5]];
  const getManifoldScript = (rotX: number, rotY: number, rotZ: number) =>
      `import {Manifold} from \'manifold-3d/manifoldCAD\';\n` +
      `export default Manifold\n` +
      `  .hull(${JSON.stringify(pts)})\n` +
      `  .rotate(${rotX}, ${rotY}, ${rotZ});\n`;
  const getGltfScript = (rotX: number, rotY: number, rotZ: number) =>
      `import {Manifold, GLTFNode} from \'manifold-3d/manifoldCAD\';\n` +
      `const node = new GLTFNode();` +
      `node.manifold = Manifold\n` +
      `  .hull(${JSON.stringify(pts)});\n` +
      `node.rotation = [${rotX}, ${rotY}, ${rotZ}];\n` +
      `export default node;`;

  const getPoints = async (script: string) => {
    // Evaluate, export it and re-import the model.
    // This ensures that glTF transformations are applied.
    const options = {mimetype: 'model/gltf-binary'};
    const doc = await worker.evaluate(script);
    const buffer = await toArrayBuffer(doc, options);
    const model = await importer.importManifold(buffer, options);
    return meshToVec3Array(model.getMesh());
  };

  // Essentially, just waggle the model around a little bit and make sure that
  // we get the same result from each script.
  const angles = [-30, 0, 30];
  describe.for(angles)('Rotate X by %i', (rotX) => {
    describe.for(angles)('Rotate Y by %i', (rotY) => {
      describe.for(angles)('Rotate Z by %i', (rotZ) => {
        test('Manifold and glTF rotations match', async () => {
          const manifoldScript = getManifoldScript(rotX, rotY, rotZ);
          const gltfScript = getGltfScript(rotX, rotY, rotZ);
          const manifoldPts = await getPoints(manifoldScript);
          const gltfPts = await getPoints(gltfScript);

          expect(equalsVec3Array(manifoldPts, gltfPts)).toBeTruthy();
        });
      });
    });
  });
});

suite('GLTFNode', () => {
  test('clone()', () => {
    const parent = new GLTFNode();
    const node = new GLTFNode(parent);
    const clone = node.clone();

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(GLTFNode);
    expect(clone.parent).toBe(parent);
  });

  test('clone(newParent)', () => {
    const parent = new GLTFNode();
    const node = new GLTFNode(parent);
    const cloneParent = new GLTFNode();
    const clone = node.clone(cloneParent);

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(GLTFNode);
    expect(clone.parent).toBe(cloneParent);
  });
});

suite('GLTFNodeTracked', () => {
  test('clone()', () => {
    const parent = new GLTFNode();
    const node = new GLTFNodeTracked(parent);
    const clone = node.clone();

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(GLTFNode);
    expect(clone).toBeInstanceOf(GLTFNodeTracked);
    expect(clone.parent).toBe(parent);
  });

  test('clone(newParent)', () => {
    const parent = new GLTFNode();
    const node = new GLTFNodeTracked(parent);
    const cloneParent = new GLTFNode();
    const clone = node.clone(cloneParent);

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(GLTFNode);
    expect(clone).toBeInstanceOf(GLTFNodeTracked);
    expect(clone.parent).toBe(cloneParent);
  });
});

suite('VisualizationGLTFNode', () => {
  test('clone()', async () => {
    const url = new URL('../test/fixtures/models/box.glb', import.meta.url);
    const doc = await importer.readModel(url);
    const parent = new GLTFNode();
    const node = new VisualizationGLTFNode(parent);
    node.document = doc;
    const clone = node.clone();

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(VisualizationGLTFNode);
    expect(clone.document).toEqual(doc);
    expect(clone.parent).toBe(parent);
  });

  test('clone(newParent)', async () => {
    const url = new URL('../test/fixtures/models/box.glb', import.meta.url);
    const doc = await importer.readModel(url);
    const parent = new GLTFNode();
    const node = new VisualizationGLTFNode(parent);
    node.document = doc;
    const cloneParent = new GLTFNode();
    const clone = node.clone(cloneParent);

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(VisualizationGLTFNode);
    expect(clone.document).toEqual(doc);
    expect(clone.parent).toBe(cloneParent);
  });
});

suite('CrossSectionGTLFNode', () => {
  test('clone()', async () => {
    const parent = new GLTFNode();
    const node = new CrossSectionGLTFNode(parent)
    const clone = node.clone();

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(CrossSectionGLTFNode);
    expect(clone.parent).toBe(parent);
  });

  test('clone(newParent)', async () => {
    const parent = new GLTFNode();
    const node = new CrossSectionGLTFNode(parent)
    const cloneParent = new GLTFNode();
    const clone = node.clone(cloneParent);

    expect(clone).toBeInstanceOf(BaseGLTFNode);
    expect(clone).toBeInstanceOf(CrossSectionGLTFNode);
    expect(clone.parent).toBe(cloneParent);
  });
});

suite('anyToGLTFNodeList()', () => {
  test('Rejects generic objects', async () => {
    const script = `export default {};`;

    const fn = async () => await worker.evaluate(script);
    await expect(fn()).rejects.toThrow();
  });

  test('Rejects empty arrays', async () => {
    const script = `export default [];`;

    const fn = async () => await worker.evaluate(script);
    await expect(fn()).rejects.toThrow();
  });

  test('Accepts CrossSection objects', async () => {
    const script = `import {CrossSection} from 'manifold-3d/manifoldCAD';\n` +
        `export default CrossSection.circle(1.0);`;

    const fn = async () => await worker.evaluate(script);
    await expect(fn()).resolves.toBeDefined();
  });

  test('Accepts Manifold objects', async () => {
    const script = `import {Manifold} from 'manifold-3d/manifoldCAD';\n` +
        `export default Manifold.cube(1.0);`;

    const fn = async () => await worker.evaluate(script);
    await expect(fn()).resolves.toBeDefined();
  });

  test('Accepts empty Manifold objects', async () => {
    const script = `import {Manifold} from 'manifold-3d/manifoldCAD';\n` +
        `export default Manifold.hull([]);`;

    const fn = async () => await worker.evaluate(script);
    await expect(fn()).resolves.toBeDefined();
  });

  test('Throws when .crossSection is empty', async () => {
    const script =
        `import {CrossSectionGLTFNode} from 'manifold-3d/manifoldCAD';\n` +
        `const node = new CrossSectionGLTFNode()` +
        `export default node;`;

    const fn = async () => await worker.evaluate(script);
    await expect(fn()).rejects.toThrow();
  });
});
suite('GLTFNode transform validation', () => {
  type Transform = 'translation'|'rotation'|'scale';

  const createScript = (property: Transform, value: string) => `
    import {Manifold, GLTFNode} from 'manifold-3d/manifoldCAD';

    const node = new GLTFNode();
    node.manifold = Manifold.cube([10, 10, 10], true);
    node.${property} = ${value};

    export default node;
  `;

  test.each(['translation', 'rotation', 'scale'] as const)(
      'rejects scalar fixed %s values', async property => {
        const script = createScript(property, '2');

        await expect(worker.evaluate(script))
            .rejects.toThrow(`Invalid GLTFNode.${
                property}: expected a 3-element array of finite numbers.`);
      });

  test.each(['translation', 'rotation', 'scale'] as const)(
      'rejects scalar animated %s values', async property => {
        const script = createScript(property, '(t) => 1 + t');

        await expect(worker.evaluate(script))
            .rejects.toThrow(`Invalid GLTFNode.${
                property}: expected a 3-element array of finite numbers.`);
      });

  test.each(['[NaN, 1, 1]', '[Infinity, 1, 1]', '[1, 2]', '[1, 2, 3, 4]'])(
      'rejects invalid scale vector %s', async value => {
        const script = createScript('scale', value);

        await expect(worker.evaluate(script))
            .rejects.toThrow(/Invalid GLTFNode.scale/);
      });

  test('accepts a valid fixed scale', async () => {
    const script = createScript('scale', '[2, 2, 2]');

    await expect(worker.evaluate(script)).resolves.toBeDefined();
  });

  test('accepts a valid animated scale', async () => {
    const script = createScript('scale', '(t) => [1 + t, 1 + t, 1 + t]');

    await expect(worker.evaluate(script)).resolves.toBeDefined();
  });
});

suite('Default export of a GLTFNode subtree', () => {
  const model = `
import {GLTFNode, Manifold, getGLTFNodes} from 'manifold-cad/manifoldCAD';
const shape = Manifold.cube([1, 2, 3]);
const outer = new GLTFNode();
outer.name = 'outer';
outer.translation = [-2, 3, 6];
outer.rotation = [10, 0, 0];
outer.manifold = shape;
const group = new GLTFNode(outer);
group.name = 'group';
group.translation = [20, 5, 7];
group.rotation = [0, 0, 90];
group.scale = [-2, 2, 2];
group.manifold = shape;
const selected = new GLTFNode(group);
selected.name = 'selected';
selected.translation = [2, 3, 4];
selected.rotation = [0, 0, 35];
selected.material = {baseColorFactor: [0.125, 0.25, 0.5]};
selected.manifold = shape;
const child = new GLTFNode(selected);
child.name = 'child';
child.translation = [1, 0, 0];
child.material = {baseColorFactor: [0.5, 0.25, 0.125]};
child.manifold = shape;
const leaf = new GLTFNode(child);
leaf.name = 'leaf';
leaf.translation = [0, 1, 0];
leaf.manifold = shape;
const sibling = new GLTFNode(group);
sibling.name = 'sibling';
sibling.manifold = shape;
`;

  async function exportNodes(body: string) {
    const doc = await worker.evaluate(model + '\n' + body);
    const binary = await toArrayBuffer(doc, {mimetype: 'model/gltf-binary'});
    return (await fromArrayBuffer(binary)).getRoot().listNodes();
  }

  test(
      'includes every descendant once for overlapping selections', async () => {
        const nodes = await exportNodes(
            'export default [child, [selected, group], selected];');
        expect(nodes.map(node => node.getName()).sort()).toEqual([
          'child', 'group', 'leaf', 'selected', 'sibling', 'wrapper'
        ]);
        const parentNames = Object.fromEntries(nodes.map(
            node => [node.getName(), node.getParentNode()?.getName()]));
        expect(parentNames).toMatchObject({
          group: 'wrapper',
          selected: 'group',
          child: 'selected',
          leaf: 'child',
          sibling: 'group'
        });
      });

  test(
      'only discovers untracked nodes connected to the selection', async () => {
        const parent = new GLTFNode();
        const child = new GLTFNode(parent);
        const unrelated = new GLTFNode();
        const nodes = await anyToGLTFNodeList(parent);
        expect(nodes).toHaveLength(2);
        expect(nodes[0]).toBe(parent);
        expect(nodes[1]).toBe(child);
        expect(nodes).not.toContain(unrelated);
      });

  test(
      'exports a single root with its children and grandchildren', async () => {
        const nodes = await exportNodes('export default group;');
        expect(nodes.filter(node => node.getMesh())
                   .map(node => node.getName())
                   .sort())
            .toEqual(['child', 'group', 'leaf', 'selected', 'sibling']);
      });

  test.each([
    false, true
  ])('preserves subtree transforms and materials (shear: %s)', async shear => {
    const setup = shear ? 'group.scale = [-2, 3, 1];\n' : '';
    const full = await exportNodes(setup + 'export default getGLTFNodes();');
    const nodes = await exportNodes(setup + 'export default selected;');
    const lookup = new Map(nodes.map(node => [node.getName(), node]));
    expect(lookup.has('outer')).toBe(false);
    expect(lookup.has('group')).toBe(false);
    expect(lookup.has('sibling')).toBe(false);
    expect(
        nodes.filter(node => node.getMesh()).map(node => node.getName()).sort())
        .toEqual(['child', 'leaf', 'selected']);
    expect(nodes.length).toBe(shear ? 6 : 4);
    expect(lookup.get('selected')!.getParentNode()?.getName())
        .toBe(shear ? '' : 'wrapper');
    expect(lookup.get('child')!.getParentNode()?.getName()).toBe('selected');
    expect(lookup.get('leaf')!.getParentNode()?.getName()).toBe('child');

    for (const name of ['selected', 'child', 'leaf']) {
      const expected = full.find(node => node.getName() === name)!;
      const actual = lookup.get(name)!;
      const matrix = expected.getWorldMatrix();
      actual.getWorldMatrix().forEach(
          (value, i) => expect(value).toBeCloseTo(matrix[i], 9));
      const expectedPrimitive = expected.getMesh()!.listPrimitives()[0];
      const actualPrimitive = actual.getMesh()!.listPrimitives()[0];
      expect(actualPrimitive.getMaterial()!.getBaseColorFactor())
          .toEqual(expectedPrimitive.getMaterial()!.getBaseColorFactor());
      expect(actualPrimitive.getAttribute('POSITION')!.getArray())
          .toEqual(expectedPrimitive.getAttribute('POSITION')!.getArray());
    }
    // The negative scale (reflection) must remain in the selected root TRS
    // when the full affine transform can be represented without a pivot.
    if (!shear) {
      const [x, y, z] = lookup.get('selected')!.getScale();
      expect(x * y * z).toBeLessThan(0);
    }
  });

  test.each([
    {multipleRoots: false, overrideTranslation: false},
    {multipleRoots: false, overrideTranslation: true},
    {multipleRoots: true, overrideTranslation: false},
  ])('preserves imported ancestor transforms without its assets (%j)',
     async ({multipleRoots, overrideTranslation}) => {
       const doc = new Document();
       const buffer = doc.createBuffer();
       const positions =
           doc.createAccessor()
               .setType(Accessor.Type.VEC3)
               .setArray(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]))
               .setBuffer(buffer);
       const material = doc.createMaterial('ancestor-only material');
       const mesh = doc.createMesh('ancestor-only mesh')
                        .addPrimitive(doc.createPrimitive()
                                          .setAttribute('POSITION', positions)
                                          .setMaterial(material));
       const root = doc.createNode('imported ancestor')
                        .setMesh(mesh)
                        .setTranslation([2, 3, 4])
                        .setRotation([0, 0, Math.SQRT1_2, Math.SQRT1_2])
                        .setScale([2, 3, 1]);
       const scene = doc.createScene().addChild(root);
       if (multipleRoots) {
         scene.addChild(doc.createNode('imported extra').setMesh(mesh));
       }

       const options = {mimetype: 'model/gltf-binary'};
       const bytes = [...new Uint8Array(await toArrayBuffer(doc, options))];
       const model = `
import {GLTFNode, Manifold, importModel} from 'manifold-cad/manifoldCAD';
const group = await importModel(new Uint8Array(${
           JSON.stringify(bytes)}).buffer, ${JSON.stringify(options)});
group.name = 'imported group';
${overrideTranslation ? 'group.translation = [9, -6, 12];' : ''}
const part = new GLTFNode(group);
part.name = 'part';
part.manifold = Manifold.cube([1, 2, 3]);
part.translation = [1, 2, 3];
part.rotation = [13, 46, 27];
const detail = new GLTFNode(part);
detail.name = 'detail';
detail.manifold = Manifold.cube([1, 1, 2]);
detail.translation = [3, 4, 5];
const sibling = new GLTFNode(group);
sibling.name = 'unselected sibling';
sibling.manifold = Manifold.cube([3, 3, 3]);
`;
       async function build(result: string) {
         const output =
             await worker.evaluate(model + 'export default ' + result);
         return (await fromArrayBuffer(await toArrayBuffer(output, options)))
             .getRoot();
       }
       const full = await build('[group, part, detail, sibling]');
       const selected = await build('[detail, part, detail]');
       expect(full.listMeshes().some(
                  mesh => mesh.getName() === 'ancestor-only mesh'))
           .toBe(true);
       expect(selected.listMaterials().some(
                  material => material.getName() === 'ancestor-only material'))
           .toBe(false);
       expect(selected.listNodes()
                  .filter(node => node.getMesh())
                  .map(node => node.getName())
                  .sort())
           .toEqual(['detail', 'part']);
       for (const name of ['part', 'detail']) {
         const expected =
             full.listNodes().find(node => node.getName() === name)!;
         const actual =
             selected.listNodes().find(node => node.getName() === name)!;
         actual.getWorldMatrix().forEach(
             (value, i) =>
                 expect(value).toBeCloseTo(expected.getWorldMatrix()[i], 9));
       }
     });

  test('keeps a missing animated ancestor as a transform only', async () => {
    const body = model +
        '\ngroup.rotation = t => [0, 0, 90 * t];\nexport default selected;';
    const doc = await worker.evaluate(body);
    const binary = await toArrayBuffer(doc, {mimetype: 'model/gltf-binary'});
    const root = (await fromArrayBuffer(binary)).getRoot();
    const selected =
        root.listNodes().find(node => node.getName() === 'selected')!;
    const transform = selected.getParentNode()!;
    expect(transform.getName()).toBe('');
    expect(transform.getMesh()).toBeNull();
    expect(root.listNodes().some(node => node.getName() === 'group'))
        .toBe(false);
    const channel = root.listAnimations()[0].listChannels().find(
        candidate => candidate.getTargetNode() === transform);
    expect(channel?.getTargetPath()).toBe('rotation');
    const samples = channel!.getSampler()!.getOutput()!.getArray()!;
    expect(samples[2]).toBeCloseTo(0);
    expect(samples[samples.length - 2]).toBeCloseTo(Math.SQRT1_2);
  });
});
