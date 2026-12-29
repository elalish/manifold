import {Document} from '@gltf-transform/core';
import {unzipSync} from 'fflate';
import {afterEach, expect, test} from 'vitest';

import {toArrayBuffer} from './export-3mf.ts';
import {writeMesh} from './gltf-io.ts';
import {GLTFNode} from './gltf-node.ts';
import {cleanup, GLTFNodesToGLTFDoc} from './scene-builder.ts';
import {getManifoldModule} from './wasm.ts';

afterEach(cleanup);

async function modelItems(doc: Document) {
  const files = unzipSync(new Uint8Array(await toArrayBuffer(doc)));
  const xml = new TextDecoder().decode(files['3D/3dmodel.model']);
  const objects = [...xml.matchAll(/<object[^>]*>[\s\S]*?<\/object>/g)].map(
      ([object]) => ({
        id: object.match(/id="(\d+)"/)![1],
        name: object.match(/name="([^"]*)"/)?.[1],
        children: [...object.matchAll(/<component objectid="(\d+)"/g)].map(
            ([, id]) => id)
      }));
  const items =
      [...xml.matchAll(/<item objectid="(\d+)" transform="([^"]+)"/g)].map(
          ([, id, transform]) => ({
            object: objects.find(object => object.id === id)!,
            transform: transform.split(' ').map(Number).map(
                value => value === 0 ? 0 : value)
          }));
  return {objects, items};
}

test('independent ManifoldCAD parts are separate 3MF build items', async () => {
  const {Manifold} = await getManifoldModule();
  const cube = Manifold.cube(2);
  try {
    const base = new GLTFNode();
    base.name = 'Base';
    base.manifold = cube;
    const lid = new GLTFNode();
    lid.name = 'Lid';
    lid.manifold = cube;
    lid.translation = [10, 20, 30];
    lid.scale = [2, 3, 4];
    lid.rotation = [0, 0, 90];
    const doc = await GLTFNodesToGLTFDoc([base, lid]);
    const {objects, items} = await modelItems(doc);
    expect(items.map(item => item.object.name)).toEqual(['Base', 'Lid']);
    expect(items[1].transform).toEqual([
      0, 2, 0, -3, 0, 0, 0, 0, 4, 10, 20, 30
    ]);
    expect(objects.some(object => object.name === 'wrapper')).toBe(false);
  } finally {
    cube.delete();
  }
});

test('a user group named wrapper remains one build item', async () => {
  const {Manifold} = await getManifoldModule();
  const cube = Manifold.cube(2);
  try {
    const group = new GLTFNode();
    group.name = 'wrapper';
    group.translation = [7, 8, 9];
    const base = new GLTFNode(group);
    base.name = 'Base';
    base.manifold = cube;
    const lid = new GLTFNode(group);
    lid.name = 'Lid';
    lid.manifold = cube;
    lid.translation = [10, 0, 0];
    const {objects, items} =
        await modelItems(await GLTFNodesToGLTFDoc([group, base, lid]));
    expect(items).toHaveLength(1);
    expect(items[0].object.name).toBe('wrapper');
    expect(items[0].transform.slice(9)).toEqual([7, 8, 9]);
    const names = items[0].object.children.map(
        id => objects.find(object => object.id === id)?.name);
    expect(names).toEqual(['Base', 'Lid']);
  } finally {
    cube.delete();
  }
});

test('an ordinary glTF root named wrapper is not flattened', async () => {
  const {Manifold} = await getManifoldModule();
  const cube = Manifold.cube(2);
  try {
    const doc = new Document();
    const mesh = writeMesh(doc, cube.getMesh(), new Map());
    const root = doc.createNode('wrapper');
    root.addChild(doc.createNode('first').setMesh(mesh));
    root.addChild(doc.createNode('second').setMesh(mesh));
    doc.createScene().addChild(root);
    const {items} = await modelItems(doc);
    expect(items).toHaveLength(1);
    expect(items[0].object.name).toBe('wrapper');
    expect(items[0].object.children).toHaveLength(2);
  } finally {
    cube.delete();
  }
});
