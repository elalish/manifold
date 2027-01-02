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
import {strToU8, unzipSync, zipSync} from 'fflate';
import {beforeAll, expect, suite, test} from 'vitest';

import {colorOf, toArrayBuffer} from './export-3mf.ts';
import {toArrayBuffer as writeGLB} from './gltf-io.ts';
import {fromArrayBuffer} from './import-3mf.ts';
import {importManifold, importModel} from './import-model.ts';
import {GLTFNodesToGLTFDoc} from './scene-builder.ts';
import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => {
  await wasm.getManifoldModule();
});

const exportScript = async (body: string) => {
  const script = `import {Manifold, GLTFNode, setMaterial, only} from ` +
      `'manifold-3d/manifoldCAD';\n${body}`;
  const buffer = await toArrayBuffer(await worker.evaluate(script));
  return {
    buffer,
    xml: new TextDecoder().decode(
        unzipSync(new Uint8Array(buffer))['3D/3dmodel.model'])
  };
};

// The color of every triangle of every mesh object, as 3MF readers see it.
const triangleColors = (xml: string) => {
  const group = new Map<string, string[]>();
  for (const [, id, body] of xml.matchAll(
           /<basematerials id="(\d+)">([\s\S]*?)<\/basematerials>/g)) {
    group.set(
        id, [...body.matchAll(/displaycolor="([^"]+)"/g)].map(([, c]) => c));
  }
  const objects = new Map<string, Map<string, number>>();
  for (const [, attrs, body] of xml.matchAll(
           /<object ([^>]*)>([\s\S]*?)<\/object>/g)) {
    if (!body.includes('<mesh>')) continue;
    const attr = (name: string, from: string) =>
        new RegExp(` ${name}="([^"]*)"`).exec(` ${from}`)?.[1];
    const counts = new Map<string, number>();
    for (const [triangle] of body.matchAll(/<triangle [^>]*>/g)) {
      const pid = attr('pid', triangle) ?? attr('pid', attrs)!;
      const index = attr('p1', triangle) ?? attr('pindex', attrs)!;
      const color = group.get(pid)![Number(index)];
      counts.set(color, (counts.get(color) ?? 0) + 1);
    }
    objects.set(attr('id', attrs)!, counts);
  }
  return objects;
};

const twoTone = `
const body = setMaterial(Manifold.cube(20, true), {baseColorFactor: [1, 1, 0]});
const knob = setMaterial(Manifold.cylinder(15, 4, 4, 32), {baseColorFactor: [0, 1, 0]});
const node = new GLTFNode();
node.name = 'two-tone part';
node.manifold = body.add(knob);
export default node;`;

const coloredCopies = `
const shape = Manifold.cylinder(10, 5, 5, 32);
const colors = [[1, 0.5, 0], [0.5, 0, 1], [1, 0.5, 0]];
export default colors.map((baseColorFactor, i) => {
  const node = new GLTFNode();
  node.manifold = shape;
  node.material = {baseColorFactor};
  node.translation = [15 * i, 0, 0];
  return node;
});`;

suite('3MF export colors', () => {
  test('converts linear glTF colors to sRGB', () => {
    const doc = new GLTFTransform.Document();
    const material = (rgba: [number, number, number, number]) =>
        doc.createMaterial().setBaseColorFactor(rgba);
    expect(colorOf(material([1, 0, 0, 1]))).toBe('#FF0000');
    expect(colorOf(material([0.5, 0.2, 0, 1]))).toBe('#BC7C00');
    expect(colorOf(material([0, 0, 1, 0.5]))).toBe('#0000FF80');
    expect(colorOf(null)).toBe('#FFFFFF');
  });

  test('gives each part its own color', async () => {
    const {xml} = await exportScript(`
const red = new GLTFNode();
red.manifold = Manifold.cube(10);
red.material = {baseColorFactor: [1, 0, 0]};
const blue = new GLTFNode();
blue.manifold = Manifold.sphere(6, 32).translate([20, 0, 0]);
blue.material = {baseColorFactor: [0, 0, 1]};
export default [red, blue];`);
    const colors = [...triangleColors(xml).values()];
    expect(colors).toHaveLength(2);
    expect(colors.map(counts => [...counts.keys()]).sort()).toEqual([
      ['#0000FF'], ['#FF0000']
    ]);
  });

  test('colors triangles of a part that mixes materials', async () => {
    const {xml} = await exportScript(twoTone);
    const [counts] = [...triangleColors(xml).values()];
    expect([...counts.keys()].sort()).toEqual(['#00FF00', '#FFFF00']);
    // The object's color covers most triangles, the rest name their own.
    const objectTag = /<object [^>]*pindex="\d+"[^>]*>/.exec(xml)![0];
    expect(objectTag).toMatch(/pid="\d+"/);
    const own = xml.match(/<triangle [^>]* p1="\d+"/g)!.length;
    expect(own).toBe(Math.min(...counts.values()));
  });

  test('gives a clone in another color its own object', async () => {
    const {xml} = await exportScript(coloredCopies);
    const objects = triangleColors(xml);
    // The two orange copies share one mesh.
    expect([...objects.values()].map(counts => [...counts.keys()]).sort())
        .toEqual([['#BC00FF'], ['#FFBC00']]);
    // Both orange parts point at the orange mesh.
    const orange = [...objects].find(([, counts]) => counts.has('#FFBC00'))![0];
    const references =
        [...xml.matchAll(/<component objectid="(\d+)"/g)].map(([, id]) => id);
    expect(references.filter(id => id === orange)).toHaveLength(2);
  });

  test.each(['current', 'legacy'])(
      'keeps both colors and placements after reimporting a %s GLB',
      async version => {
        const doc = await worker.evaluate(
            `import {GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';\n` +
            coloredCopies);
        const meshes = doc.getRoot().listMeshes();
        if (version === 'legacy') {
          // Older GLBs stored a JSON copy of the source mesh in extras.
          meshes[1].setExtras({clonedFrom: {propertyType: 'Mesh'}});
        } else {
          for (const mesh of meshes) {
            expect(mesh.getExtras()).not.toHaveProperty('clonedFrom');
          }
        }
        const model = await importModel(
            await writeGLB(doc), {mimetype: 'model/gltf-binary'});
        const scene = await GLTFNodesToGLTFDoc([model]);
        const result = await fromArrayBuffer(await toArrayBuffer(scene));
        const parts = result.getRoot().listNodes().filter(n => n.getMesh());
        const colors = parts.map(
            n => ({
              x: Math.round(1000 * n.getWorldTranslation()[0]),
              color: colorOf(n.getMesh()!.listPrimitives()[0].getMaterial())
            }));
        expect(colors.sort((a, b) => a.x - b.x)).toEqual([
          {x: 0, color: '#FFBC00'}, {x: 15, color: '#BC00FF'},
          {x: 30, color: '#FFBC00'}
        ]);
      });

  test('keeps real colors while only() ghosts the preview', async () => {
    const script = `
const shape = Manifold.cube(10).subtract(
    only(Manifold.cylinder(12, 2, 2, 16).translate([5, 5, -1])));
const colors = [[1, 0, 0], [0, 0, 1], [1, 0, 0]];
export default colors.map((baseColorFactor, i) => {
  const node = new GLTFNode();
  node.manifold = shape;
  node.material = {baseColorFactor};
  node.translation = [15 * i, 0, 0];
  return node;
});`;
    const {xml} = await exportScript(script);
    expect(xml).not.toContain('#BCBCBC');
    // The blue copy of the shape is a clone of the red one.
    expect([...triangleColors(xml).values()]
               .map(counts => [...counts.keys()])
               .sort())
        .toEqual([['#0000FF'], ['#FF0000']]);

    // The preview itself is still ghosted.
    const doc = await worker.evaluate(
        `import {Manifold, GLTFNode, setMaterial, only} from ` +
        `'manifold-3d/manifoldCAD';\n${script}`);
    const ghosted =
        doc.getRoot().listMaterials().filter(m => colorOf(m) === '#BCBCBC40');
    expect(ghosted.length).toBeGreaterThan(0);
  });

  test('escapes material names', async () => {
    const {xml} = await exportScript(`
const node = new GLTFNode();
node.manifold = Manifold.cube(10);
node.material = {name: 'R&D <test> "1" $& Silk', baseColorFactor: [1, 0, 0]};
export default node;`);
    // \`$&\` would be replaced by the matched text in a replacement string.
    expect(xml).toContain(
        'name="R&amp;D &lt;test&gt; &quot;1&quot; $&amp; Silk"');
    expect(xml.match(/<resources>/g)).toHaveLength(1);
  });
});

const model3MF = (resources: string, triangles: string, objectAttrs = '') => {
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
       xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">
  <resources>${resources}
    <object id="1"${objectAttrs}><mesh>
      <vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/>
        <vertex x="0" y="1" z="0"/><vertex x="0" y="0" z="1"/></vertices>
      <triangles>${triangles}</triangles>
    </mesh></object>
  </resources>
  <build><item objectid="1"/></build>
</model>`;
  return zipSync({'3D/3dmodel.model': strToU8(xml)}).buffer as ArrayBuffer;
};

const colorsByTriangles = (doc: GLTFTransform.Document) =>
    doc.getRoot().listMeshes()[0].listPrimitives().map(
        primitive => ({
          triangles: primitive.getIndices()!.getCount() / 3,
          color: primitive.getMaterial()!.getBaseColorFactor().map(
              c => Math.round(c * 1000) / 1000)
        }));

suite('3MF import colors', () => {
  const tetrahedron =
      (p1: string[]) => [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
                            .map(
                                ([a, b, c], i) => `<triangle v1="${a}" v2="${
                                    b}" v3="${c}"${p1[i] ? ` ${p1[i]}` : ''}/>`)
                            .join('');

  test('reads object and triangle colors from basematerials', async () => {
    const doc = await fromArrayBuffer(model3MF(
        `<basematerials id="2"><base name="red" displaycolor="#FF0000"/>
         <base name="orange" displaycolor="#FF8000"/></basematerials>`,
        tetrahedron(['', '', 'pid="2" p1="1"', 'p1="1"']),
        ' pid="2" pindex="0"'));
    expect(colorsByTriangles(doc)).toEqual([
      {triangles: 2, color: [1, 0, 0, 1]},
      {triangles: 2, color: [1, 0.216, 0, 1]},
    ]);
    expect(doc.getRoot().listMaterials().map(m => m.getName()))
        .toEqual(expect.arrayContaining(['red', 'orange']));
  });

  test('reads colorgroups from the materials extension', async () => {
    const doc = await fromArrayBuffer(model3MF(
        `<m:colorgroup id="5"><m:color color="#0000FF80"/></m:colorgroup>`,
        tetrahedron(['pid="5" p1="0"'])));
    const colors = colorsByTriangles(doc);
    expect(colors).toContainEqual({triangles: 1, color: [0, 0, 1, 0.502]});
    expect(colors.reduce((sum, {triangles}) => sum + triangles, 0)).toBe(4);
  });

  test(
      'uses the default material for missing or unreadable colors',
      async () => {
        const doc = await fromArrayBuffer(model3MF(
            `<basematerials id="2"><base displaycolor="red"/></basematerials>`,
            tetrahedron(
                ['pid="2" p1="0"', 'pid="9" p1="0"', 'pid="2" p1="7"'])));
        expect(colorsByTriangles(doc)).toEqual([
          {triangles: 4, color: [1, 1, 1, 1]},
        ]);
      });

  // Two closed cubes in one object that touch at a face without sharing
  // vertices. Splitting triangles by color must not join them into one part.
  test.each([
    ['one color', () => 0],
    ['alternating colors', (tri: number) => tri % 2],
  ])('keeps touching parts apart with %s', async (_, color) => {
    const cube = [
      [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
      [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]
    ];
    let vertices = '';
    let triangles = '';
    for (const offset of [0, 1]) {
      for (let i = 0; i < 8; ++i) {
        vertices += `<vertex x="${10 * (offset + (i & 1))}" y="${
            10 * ((i >> 1) & 1)}" z="${10 * (i >> 2)}"/>`;
      }
      cube.forEach(([a, b, c], i) => {
        const v = 8 * offset;
        triangles += `<triangle v1="${a + v}" v2="${b + v}" v3="${c + v}" p1="${
            color(12 * offset + i)}"/>`;
      });
    }
    const xml = `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <basematerials id="2"><base displaycolor="#FF0000"/><base displaycolor="#00FF00"/></basematerials>
    <object id="1" pid="2" pindex="0"><mesh>
      <vertices>${vertices}</vertices><triangles>${triangles}</triangles>
    </mesh></object>
  </resources>
  <build><item objectid="1"/></build>
</model>`;
    const buffer = zipSync({'3D/3dmodel.model': strToU8(xml)}).buffer;
    const model =
        await importManifold(buffer as ArrayBuffer, {mimetype: 'model/3mf'});
    expect(model.numVert()).toBe(16);
    expect(model.decompose()).toHaveLength(2);
  });

  test('round-trips the colors of an exported model', async () => {
    const {buffer, xml} = await exportScript(twoTone);
    const exported = [...triangleColors(xml).values()][0];
    const doc = await fromArrayBuffer(buffer);
    const imported = colorsByTriangles(doc);
    expect(imported.map(({triangles}) => triangles).sort()).toEqual([
      ...exported.values()
    ].sort());
    expect(imported.map(({color}) => color).sort()).toEqual([
      [0, 1, 0, 1], [1, 1, 0, 1]
    ]);
  });
});
