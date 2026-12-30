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

import {expect, suite, test, vi} from 'vitest';

import {bundleCode, transpileCode} from './bundler.ts';
import * as worker from './worker.ts';

suite('Bundler', () => {
  test('Sets all manifoldCAD methods and properties', async () => {
    // Generate a list of known manifoldCAD keys outside of the worker.
    // Throw if any of them are undefined inside the worker.
    // This is mapped in `manifoldCADExportNames`, in `bundler.ts`.
    // Metaprogramming like this works in a test, but the bundler doesn't have
    // (and shouldn't need) an instantiated copy of manifoldCAD.
    const manifoldCAD = await import('./manifoldCAD.ts');
    const keys = Object
                     .keys(manifoldCAD)
                     // @ts-ignore
                     .filter(key => 'undefined' !== typeof manifoldCAD[key]);

    const script = `import * as manifoldCAD from 'manifold-3d/manifoldCAD';` +
        `const check = () => {` +
        `  const keys=${JSON.stringify(keys)};` +
        `  for (const key of keys) {` +
        `    if ('undefined' === typeof manifoldCAD[key]) {` +
        `      throw new Error(\`manifoldCAD.\${key} is not defined inside manifoldCAD.\`);` +
        `    }` +
        `  }` +
        `  return manifoldCAD.Manifold.sphere(1);` +
        `};` +
        `export default check;`;
    await expect(worker.evaluate(script)).to.resolves.not.toBeNull();
  });

  test('Accepts manifold-cad/manifoldCAD as the import name', async () => {
    const script = `import {Manifold} from 'manifold-cad/manifoldCAD';` +
        `export default Manifold.sphere(1);`;
    await expect(worker.evaluate(script)).to.resolves.not.toBeNull();
  });

  test('Accepts manifold-cad/manifoldCAD in a library', async () => {
    const files = {
      'lib.js': `import {Manifold} from 'manifold-cad/manifoldCAD';` +
          `export const ball = () => Manifold.sphere(1);`
    };
    const script = `import {ball} from 'lib.js';` +
        `export default ball();`;
    await expect(worker.evaluate(script, {files})).to.resolves.not.toBeNull();
  });

  test(
      'Models run in strict mode, so globals do not leak between runs',
      async () => {
        // An implicit global from one model must not be visible to the next
        // (issue #2429).
        const run = async (code: string) => {
          await worker.evaluate(
              `import {Manifold} from 'manifold-3d/manifoldCAD';\n${code}`);
        };
        await expect(run('size = 50; export default Manifold.cube(1);'))
            .rejects.toThrow('size is not defined');
        await expect(run('export default Manifold.cube(size);'))
            .rejects.toThrow('size is not defined');
      });

  test('Bundles files whose path has backslashes (issue #1915)', async () => {
    // `\u`, `\x` and `\2` used to end up as escape sequences in the
    // generated `import.meta.url` string, which made the bundle invalid.
    const path = 'C:\\units\\xparts\\2026\\model.js';
    const files = {[path]: 'export const url = import.meta.url;'};
    const code = `import {url} from ${JSON.stringify(path)}; export {url};`;
    await expect(bundleCode(code, {files})).resolves.toBeTypeOf('string');
  });

  test('Names a missing file imported with a top-level await', async () => {
    const code = `const value = await import('./missing');` +
        `export default value;`;
    await expect(bundleCode(code))
        .rejects.toThrow('Could not resolve "./missing"');
  });

  test('Fetches a failing import once with a top-level await', async () => {
    const fetch =
        vi.spyOn(globalThis, 'fetch')
            .mockImplementation(async () => new Response('', {status: 404}));
    try {
      const code = `import value from 'https://example.com/missing.js';` +
          `export default await value;`;
      await expect(bundleCode(code)).rejects.toThrow('HTTP 404');
      expect(fetch).toHaveBeenCalledTimes(1);
    } finally {
      fetch.mockRestore();
    }
  });

  test(
      'Runs a model that needs nothing but manifoldCAD without esbuild',
      async () => {
        const script = `import {
        CrossSection as CS,
        type Vec2,
        Manifold
      } from 'manifold-cad/manifoldCAD';
      import {GLTFNode, getGLTFNodes} from "manifold-3d/manifoldCAD";
      // This doesn't require('./anything') else.
      enum Side {Short = 2, Long}
      // A name that the worker uses too.
      const module: number = await Promise.resolve(1);
      function getSize(): Vec2 {
        return [Side.Short, Side.Long];
      }
      const node = new GLTFNode();
      node.manifold = Manifold.extrude(CS.square(getSize()), module);
      export default getGLTFNodes();`.replace(/^ {6}/gm, '');
        expect(transpileCode(script)).toBeTypeOf('string');
        const doc = await worker.evaluate(script);
        const [min, max] = ['getMin', 'getMax'].map(
            method => doc.getRoot().listAccessors().find(
                accessor => accessor.getType() === 'VEC3')![method]([]));
        expect(max.map((value: number, i: number) => value - min[i])).toEqual([
          2, 3, 1
        ]);
      });

  test.each([
    [
      'another import', `import {x} from './x';
      x();`
    ],
    ['a dynamic import', `const x = await import /* later */ ('./x');`],
    ['a require', `const {x} = require('./x');`],
    ['a require in a function', `const f = () => \`\${require('./x')}\`;`],
    [
      'a require as an import', `import x = require('./x');
      x();`
    ],
    ['its own URL', `const url = import.meta.url;`],
    ['a named export', `export const x = 1;`],
    ['a namespace', `namespace $n /* note */ { export const x = 1; }`],
    [
      'a missing export', `import {Missing} from 'manifold-cad/manifoldCAD';
      Missing();`
    ],
    ['a syntax error', `const x = ;`],
    ['a name declared twice', `const x = 1; const x = 2;`],
    [
      'a return outside of a function', `if (Manifold) {
        return Manifold.cube(2);
      }`
    ],
  ])('Leaves a model with %s to esbuild', (_, line) => {
    expect(transpileCode(`import {Manifold} from 'manifold-cad/manifoldCAD';
${line.replace(/^ {6}/gm, '')}
export default Manifold.cube(1);`))
        .toBeNull();
  });

  test('Runs a model that only imports by require()', async () => {
    const script = `const {Manifold} = require('manifold-cad/manifoldCAD');
const {size} = require('./size');
export default Manifold.cube(size);`;
    const files = {'./size': 'export const size = 12;'};
    const doc = await worker.evaluate(script, {files});
    const position = doc.getRoot().listAccessors().find(
        accessor => accessor.getType() === 'VEC3')!;
    expect(position.getMax([])).toEqual([12, 12, 12]);
  });

  test(
      'Leaves a default export with a name of its own to esbuild', async () => {
        const script = `import {Manifold} from 'manifold-cad/manifoldCAD';
make();
export default function make() { return Manifold.cube(1); }`;
        expect(transpileCode(script)).toBeNull();
        await expect(worker.evaluate(script)).resolves.not.toBeNull();
      });

  test('Finds the place of an error without esbuild', async () => {
    const script = `import {
  Manifold
} from 'manifold-cad/manifoldCAD';
const half = (size: number): number => size.width.x;
export default Manifold.cube(half(2));`;
    expect(transpileCode(script)).toBeTypeOf('string');
    const error =
        await worker.evaluate(script, {filename: 'My part'}).catch(e => e);
    expect(error.manifoldStack.split('\n').slice(1)).toEqual([
      '    at half (My part:4:51)', '    at My part:5:30'
    ]);
  });
});
