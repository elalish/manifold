import {Accessor, Document, NodeIO} from '@gltf-transform/core';
import {prune} from '@gltf-transform/functions';
import Module from 'manifold-3d';
import {beforeAll, expect, test} from 'vitest';

import {makeManifoldMeshes} from './make-manifold.ts';
import {EXTManifold} from './manifold-gltf.ts';

let wasm: Awaited<ReturnType<typeof Module>>;

beforeAll(async () => {
  wasm = await Module();
  wasm.setup();
});

function createMesh(doc: Document, closed: boolean) {
  const buffer = doc.createBuffer();
  const positions =
      doc.createAccessor()
          .setBuffer(buffer)
          .setType(Accessor.Type.VEC3)
          .setArray(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]));
  const indices =
      doc.createAccessor()
          .setBuffer(buffer)
          .setType(Accessor.Type.SCALAR)
          .setArray(new Uint32Array(
              closed ? [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] : [0, 2, 1]));
  return doc.createMesh().addPrimitive(doc.createPrimitive()
                                           .setAttribute('POSITION', positions)
                                           .setIndices(indices));
}

test(
    'preserves shared mesh instances and transforms after GLB roundtrip',
    async () => {
      const doc = new Document();
      const mesh = createMesh(doc, true);
      const first = doc.createNode('first').setMesh(mesh);
      const second =
          doc.createNode('second').setMesh(mesh).setTranslation([3, 4, 5]);
      const parent = doc.createNode('parent').setScale([2, 2, 2]);
      parent.addChild(second);
      doc.createScene().addChild(first).addChild(parent);

      expect(makeManifoldMeshes(doc, wasm))
          .toEqual({allManifold: true, anyManifold: true});
      expect(first.getMesh()).not.toBeNull();
      expect(second.getMesh()).toBe(first.getMesh());
      expect(first.getMesh()).not.toBe(mesh);

      await doc.transform(prune());
      const io = new NodeIO().registerExtensions([EXTManifold]);
      const output = await io.readBinary(await io.writeBinary(doc));
      const nodes = output.getRoot().listNodes();
      const a = nodes.find(node => node.getName() === 'first')!;
      const b = nodes.find(node => node.getName() === 'second')!;
      expect(a.getMesh()).not.toBeNull();
      expect(b.getMesh()).toBe(a.getMesh());
      expect(b.getTranslation()).toEqual([3, 4, 5]);
      expect(b.getParentNode()?.getScale()).toEqual([2, 2, 2]);
      expect(output.getRoot().listMeshes()).toHaveLength(1);
    });

test(
    'removes every instance of a non-manifold mesh, preserving valid meshes',
    () => {
      const doc = new Document();
      const invalid = createMesh(doc, false);
      const valid = createMesh(doc, true);
      const a = doc.createNode().setMesh(invalid);
      const b = doc.createNode().setMesh(invalid);
      const c = doc.createNode().setMesh(valid);
      doc.createScene().addChild(a).addChild(b).addChild(c);

      expect(makeManifoldMeshes(doc, wasm))
          .toEqual({allManifold: false, anyManifold: true});
      expect(a.getMesh()).toBeNull();
      expect(b.getMesh()).toBeNull();
      expect(c.getMesh()).not.toBeNull();
    });
