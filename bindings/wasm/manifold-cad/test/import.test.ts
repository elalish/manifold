// Copyright 2025 The Manifold Authors.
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

import {Document} from '@gltf-transform/core';
import {getSceneVertexCount, VertexCountMethod} from '@gltf-transform/functions';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {afterEach, beforeEach, expect, suite, test, vi} from 'vitest';

import {bundleFile} from '../lib/bundler.ts';
import * as worker from '../lib/worker.ts';

const countVertices = (doc: Document) => {
  const scene = doc.getRoot().listScenes()[0];
  if (!scene) return -1;
  return getSceneVertexCount(scene, VertexCountMethod.UPLOAD_NAIVE);
};

beforeEach(() => worker.cleanup());

suite('From a string, the worker will', () => {
  test('Import a GLB using top-level await', async () => {
    const model = pathToFileURL(
        resolve(import.meta.dirname, './fixtures/models/box.glb'));
    const code = `
      import {importManifold} from 'manifold-cad/manifoldCAD';
      const model = await importManifold(new URL(${
        JSON.stringify(model.href)}));
      export default model;`;
    const result = await worker.evaluate(code);
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Build a model', async () => {
    const filename = resolve(import.meta.dirname, './fixtures/unitSphere.mjs');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {filename});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Convert a Manifold object into a GLTF Document', async () => {
    const filename = resolve(import.meta.dirname, './fixtures/unitSphere.mjs');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {filename});
    expect(result).toBeInstanceOf(Document);
  });

  test('Collect GLTFNodes into a GLTF Document', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/unitSphereGLTF.mjs');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {filename});
    expect(result).toBeInstanceOf(Document);
  });

  test('Build a model with local imports', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/importUnitSphere.mjs');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {filename});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Fail to find local imports without a filename', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/importUnitSphere.mjs');
    const code = await readFile(filename, 'utf-8');
    const ev = async () => await worker.evaluate(code);
    await expect(ev()).rejects.toThrowError();
  });

  test('Not look up a missing relative import on a CDN', async () => {
    // A missing saved script must not load an npm package with its name.
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const files = {
      './main': `import {Manifold} from 'manifold-cad/manifoldCAD';
          import {part} from './helper';
          export default Manifold.cube(part(1));`,
    };
    const ev = async () => await worker.evaluate(
        files['./main'], {filename: 'main', files, jsCDN: 'jsDelivr'});
    await expect(ev()).rejects.toThrowError('Could not resolve "./helper"');
    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });

  test('Bundle npm imports from a CDN', async () => {
    const filename = resolve(import.meta.dirname, '../examples/voronoi.mjs');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {filename, jsCDN: 'jsDelivr'});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Bundle npm imports from a CDN without a filename', async () => {
    const filename = resolve(import.meta.dirname, '../examples/voronoi.mjs');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {jsCDN: 'jsDelivr'});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Fails if missing a top-level manifoldCAD import', async () => {
    const filename = resolve(
        import.meta.dirname, './fixtures/unitSphereNoManifoldImport.mjs');
    const code = await readFile(filename, 'utf-8');
    const ev = async () => await worker.evaluate(code, {filename});
    await expect(ev()).rejects.toThrowError(
        /Import it by adding.*manifold-cad\/manifoldCAD/);
  });

  test('Have a specific error when missing gl-matrix', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/glMatrixNoImport.mjs');
    const code = await readFile(filename, 'utf-8');
    const ev = async () => await worker.evaluate(code, {filename});
    await expect(ev()).rejects.toThrowError(
        /ManifoldCAD no longer includes gl-matrix directly/);
  });

  test('Throw when no geometry is exported', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/noGeometryExport.mjs');
    const code = await readFile(filename, 'utf-8');
    const ev = async () => await worker.evaluate(code, {filename});
    await expect(ev()).rejects.toThrowError(/no model was exported/);
  });

  test('Throw when GLTF nodes are created but not exported', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/unitSphereGLTFNoExport.mjs');
    const code = await readFile(filename, 'utf-8');
    const ev = async () => await worker.evaluate(code, {filename});
    await expect(ev()).rejects.toThrowError(
        /GLTF Nodes were created, but not exported/);
    await expect(ev()).rejects.not.toThrowError(/no model was exported/);
  });

  test('Accept TypeScript syntax', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/typeScriptSphere.ts');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {filename});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Make isManifoldCAD() return true', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/isManifoldCAD.mjs');
    const code = await readFile(filename, 'utf-8');
    const result = await worker.evaluate(code, {filename});
    expect(countVertices(result)).toBe(8);
  });
});

suite('From the filesystem, the worker will', () => {
  test('Import a GLB using top-level await from a file', async () => {
    const filename = resolve(
        import.meta.dirname, './fixtures/importManifoldTopLevelAwait.mjs');
    const bundle = await bundleFile(filename);
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Build a model', async () => {
    const filename = resolve(import.meta.dirname, './fixtures/unitSphere.mjs');
    const bundle = await bundleFile(filename);
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Convert a Manifold object into a GLTF Document', async () => {
    const filename = resolve(import.meta.dirname, './fixtures/unitSphere.mjs');
    const bundle = await bundleFile(filename);
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(result).toBeInstanceOf(Document);
  });

  test('Collect GLTFNodes into a GLTF Document', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/unitSphereGLTF.mjs');
    const bundle = await bundleFile(filename);
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(result).toBeInstanceOf(Document);
  });

  test('Build a model with local imports', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/importUnitSphere.mjs');
    const bundle = await bundleFile(filename);
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Fail if missing a top-level manifoldCAD import', async () => {
    const filename = resolve(
        import.meta.dirname, './fixtures/unitSphereNoManifoldImport.mjs');
    const bundle = await bundleFile(filename);
    const ev = async () => await worker.evaluate(bundle, {doNotBundle: true});
    await expect(ev()).rejects.toThrowError(
        /Import it by adding.*manifold-cad\/manifoldCAD/);
  });

  test('Bundle npm imports from a CDN', async () => {
    const filename = resolve(import.meta.dirname, '../examples/voronoi.mjs');
    const bundle = await bundleFile(filename, {jsCDN: 'jsDelivr'});
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Have a specific error when missing gl-matrix', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/glMatrixNoImport.mjs');
    const bundle = await bundleFile(filename, {jsCDN: 'jsDelivr'});
    const ev = async () => await worker.evaluate(bundle, {doNotBundle: true});
    await expect(ev()).rejects.toThrowError(
        /ManifoldCAD no longer includes gl-matrix directly/);
  });

  test('Throw when no geometry is exported', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/noGeometryExport.mjs');
    const bundle = await bundleFile(filename, {jsCDN: 'jsDelivr'});
    const ev = async () => await worker.evaluate(bundle, {doNotBundle: true});
    await expect(ev()).rejects.toThrowError(/no model was exported/);
  });

  test('Throw when GLTF nodes are created but not exported', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/unitSphereGLTFNoExport.mjs');
    const bundle = await bundleFile(filename, {jsCDN: 'jsDelivr'});
    const ev = async () => await worker.evaluate(bundle, {doNotBundle: true});
    await expect(ev()).rejects.toThrowError(
        /GLTF Nodes were created, but not exported/);
    await expect(ev()).rejects.not.toThrowError(/no model was exported/);
  });

  test('Accept TypeScript syntax', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/typeScriptSphere.ts');
    const bundle = await bundleFile(filename);
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(countVertices(result)).toBeGreaterThan(0);
  });

  test('Make isManifoldCAD() return true', async () => {
    const filename =
        resolve(import.meta.dirname, './fixtures/isManifoldCAD.mjs');
    const bundle = await bundleFile(filename);
    const result = await worker.evaluate(bundle, {doNotBundle: true});
    expect(countVertices(result)).toBe(8);
  });
});

suite('Without a worker, an import will', () => {
  test('Build a model', async () => {
    const {default: result} = await import('./fixtures/unitSphere.mjs');
    expect(result.volume()).toBeCloseTo(2.9428, 0.1);
  });

  test('Not convert Manifold objects', async () => {
    const {default: result} = await import('./fixtures/unitSphere.mjs');
    expect(result).not.toBeInstanceOf(Document);
    expect(result.constructor.name).toBe('Manifold');
  });

  test('Not convert GLTFNode objects', async () => {
    const {default: result} = await import('./fixtures/unitSphereGLTF.mjs');

    expect(result.constructor.name).toBe('GLTFNode');
  });

  test('Build a model with local imports', async () => {
    const {default: result} = await import('./fixtures/importUnitSphere.mjs');
    expect(result.volume()).toBeCloseTo(2.9428, 0.1);
  });

  test('Throw if missing a top-level manifoldCAD import', async () => {
    const ev = async () => {
      const {default: result} =
          await import('./fixtures/unitSphereNoManifoldImport.mjs');
      return result;
    };
    await expect(ev()).rejects.toThrowError();
  });

  test('Throw if imports are not present', async () => {
    const ev = async () => {
      const {default: result} = await import('../examples/voronoi.mjs');
      return result;
    };
    await expect(ev()).rejects.toThrowError();
  });

  test('Not have a distinct message about gl-matrix', async () => {
    const ev = async () => await import('./fixtures/glMatrixNoImport.mjs');
    await expect(ev()).rejects.toThrowError();
    await expect(ev()).rejects.not.toThrowError(
        /ManifoldCAD no longer includes gl-matrix directly/);
  });

  test('Not throw when no geometry is exported', async () => {
    const ev = async () => {
      const {default: result} = await import('./fixtures/noGeometryExport.mjs');
      return result;
    };
    await expect(ev()).resolves.toBeFalsy();
  });

  test('Not throw when GLTF nodes are not exported', async () => {
    const ev = async () => {
      //@ts-ignore
      const {default: result} =
          await import('./fixtures/unitSphereGLTFNoExport.mjs');
      return result;
    };
    await expect(ev()).resolves.toBeFalsy();
  });

  test('Make isManifoldCAD() return false', async () => {
    const {isManifoldCADReturns, default: result} =
        await import('./fixtures/isManifoldCAD.mjs');
    expect(isManifoldCADReturns).toBeFalsy();
    expect(isManifoldCADReturns).toBeTypeOf('boolean');
    expect(result.numVert()).toBeGreaterThan(8);
  })
});
