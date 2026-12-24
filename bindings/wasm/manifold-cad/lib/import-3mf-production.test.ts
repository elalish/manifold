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

import {strToU8, zipSync} from 'fflate';
import {afterEach, expect, test} from 'vitest';

import {fromArrayBuffer} from './import-3mf.ts';
import {cleanup, importManifold} from './import-model.ts';
import {getManifoldModule} from './wasm.ts';

const core = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02';
const prod = 'http://schemas.microsoft.com/3dmanufacturing/production/2015/06';
const opc = 'http://schemas.openxmlformats.org/package/2006/relationships';
const rel = 'http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel';
const mm = 'model/3mf';
afterEach(cleanup);

function sample(mode: string) {
  let serial = 1;
  const uuid = () =>
      `p:UUID="00000000-0000-4000-8000-${String(serial++).padStart(12, '0')}"`;
  const model = (objects: string, build: string, unit = 'millimeter') =>
      `<model unit="${unit}" xml:lang="en-US" xmlns="${core}" xmlns:p="${
          prod}" requiredextensions="p"><resources>${
          objects}</resources><build ${uuid()}>${build}</build></model>`;
  const solid = (id: number, dims: number[], properties = '') => {
    const [x, y, z] = dims;
    return `<object id="${id}" type="model" ${properties} ${
        uuid()}><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="${
        x}" y="0" z="0"/><vertex x="0" y="${y}" z="0"/><vertex x="0" y="0" z="${
        z}"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="0" v2="3" v3="2"/><triangle v1="1" v2="2" v3="3"/></triangles></mesh></object>`;
  };
  const ref = (tag: string, id: number, path = '', tx = 0) =>
      `<${tag} objectid="${id}" ${uuid()} ${
          path ? `p:path="/3D/Objects/${path}.model"` :
                 ''} transform="1 0 0 0 1 0 0 0 1 ${tx} 0 0"/>`;
  const comp = (id: number, refs: string) => `<object id="${id}" type="model" ${
      uuid()}><components>${refs}</components></object>`;
  const rels = (paths: string[]) => `<Relationships xmlns="${opc}">${
      paths
          .map(
              (p, i) => `<Relationship Id="r${i}" Type="${rel}" Target="/3D/${
                  p}.model"/>`)
          .join('')}</Relationships>`;
  const parts: {[k: string]: Uint8Array} = {
    '[Content_Types].xml': strToU8(
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'),
    '_rels/.rels': strToU8(rels(['3dmodel']))
  };
  const A = [2, 3, 4], B = [6, 3, 1], D = [1, 1, 1];
  let objects = '', build = '';
  const add = (path: string, obj: string, unit = 'millimeter') => {
    parts[`3D/Objects/${path}.model`] = strToU8(model(obj, '', unit));
  };
  if (mode === 'core') {
    objects = solid(1, A) + solid(2, B) +
        comp(3, ref('component', 1) + ref('component', 2, '', 10));
    build = ref('item', 3);
  } else if (mode === 'build-collision') {
    objects = solid(1, D);
    add('B', solid(1, B));
    build = ref('item', 1, 'B', 10);
  } else if (mode === 'alias') {
    objects = solid(1, D);
    add('B', solid(1, B));
    build = ref('item', 1, 'B', 10)
                .replace('p:path=', `xmlns:part="${prod}" part:path=`);
  } else if (mode === 'other-namespace') {
    objects = solid(1, A);
    add('B', solid(1, B));
    build =
        ref('item', 1, 'B')
            .replace(
                'p:path=', 'xmlns:preview="urn:example:preview" preview:path=');
  } else if (mode === 'instances') {
    objects = comp(1, ref('component', 1, 'A') + ref('component', 1, 'A', 10));
    add('A', solid(1, A));
    build = ref('item', 1);
  } else if (mode === 'components') {
    objects = comp(3, ref('component', 1, 'A') + ref('component', 1, 'B', 10));
    add('A', solid(1, A));
    add('B', solid(1, B));
    build = ref('item', 3);
  } else if (mode === 'nested') {
    objects = solid(1, D);
    add('B', solid(1, B) + comp(2, ref('component', 1, '', 5)));
    build = ref('item', 2, 'B', 10);
  } else if (mode === 'part-colors') {
    // Both parts reuse the mesh and palette IDs but define different colors.
    const colored = (dims: number[], color: string) =>
        `<basematerials id="2"><base name="part" displaycolor="${
            color}"/></basematerials>` +
        solid(1, dims, 'pid="2" pindex="0"');
    objects = colored(A, '#FF0000');
    add('B', colored(B, '#0000FF'));
    build = ref('item', 1) + ref('item', 1, 'B', 10);
  } else if (mode === 'mixed-units') {
    objects = solid(1, D);
    add('A', solid(1, A), 'centimeter');
    build = ref('item', 1, 'A', 10);
  } else
    throw Error(mode);
  const names = Object.keys(parts)
                    .filter(p => p.endsWith('.model'))
                    .map(p => p.slice(3, -6));
  if (names.length) parts['3D/_rels/3dmodel.model.rels'] = strToU8(rels(names));
  parts['3D/3dmodel.model'] = strToU8(model(objects, build));
  const data = zipSync(parts);
  return new Blob([new Uint8Array(data)], {type: mm});
}

test.each([
  {mode: 'core', volume: 7, min: [0, 0, 0], max: [16, 3, 4]},
  {mode: 'build-collision', volume: 3, min: [10, 0, 0], max: [16, 3, 1]},
  {mode: 'components', volume: 7, min: [0, 0, 0], max: [16, 3, 4]},
  {mode: 'nested', volume: 3, min: [15, 0, 0], max: [21, 3, 1]},
  {mode: 'alias', volume: 3, min: [10, 0, 0], max: [16, 3, 1]},
  {mode: 'other-namespace', volume: 4, min: [0, 0, 0], max: [2, 3, 4]},
  {mode: 'part-colors', volume: 7, min: [0, 0, 0], max: [16, 3, 4]},
  {mode: 'instances', volume: 8, min: [0, 0, 0], max: [12, 3, 4]},
])('loads ordinary production package: $mode',
   async ({mode, volume, min, max}) => {
     await getManifoldModule();
     const m = await importManifold(sample(mode));
     try {
       const box = m.boundingBox(), v = m.volume();
       expect(v).toBeCloseTo(volume, 4);
       min.forEach((n, i) => expect(box.min[i]).toBeCloseTo(n, 4));
       max.forEach((n, i) => expect(box.max[i]).toBeCloseTo(n, 4));
     } finally {
       m.delete();
     }
   });

test(
    'does not silently give geometry the wrong size when parts declare different units',
    async () => {
      await getManifoldModule();
      await expect(importManifold(sample('mixed-units')))
          .rejects.toThrow(/different units/);
    });

test('looks up the material in the referenced model part', async () => {
  const doc = await fromArrayBuffer(await sample('part-colors').arrayBuffer());
  const [root] = doc.getRoot().listScenes()[0].listChildren();
  const colors = root.listChildren().map(
      node => node.getMesh()!.listPrimitives()[0]
                  .getMaterial()!.getBaseColorFactor());
  expect(colors).toEqual([[1, 0, 0, 1], [0, 0, 1, 1]]);
});
