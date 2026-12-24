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

import {execFile as execFileSync} from 'child_process';
import {glob} from 'glob';
import * as fs from 'node:fs/promises';
import * as path from 'path';
import {promisify} from 'util';
import {beforeAll, expect, suite, test} from 'vitest';

const execFile = promisify(execFileSync);

const resultPath = path.resolve(import.meta.dirname, './results/cli/')

beforeAll(async () => {
  await fs.mkdir(resultPath, {recursive: true});
});

const execCLI =
    async (infile: string, outfile: string = `${resultPath}/${infile}.glb`) => {
  // Run the script with node directly; Windows can't run a shebang script.
  const args = ['../bin/manifold-cad', `./fixtures/${infile}`, outfile];
  return await execFile(process.execPath, args, {cwd: import.meta.dirname});
};

suite('When executed, the CLI will', () => {
  test('Successfully build a known-good model', async () => {
    await expect(execCLI('unitSphere.mjs')).resolves.toBeDefined();
  });

  test('Export a GLB from a script using top-level await', async () => {
    const outfile = path.join(resultPath, 'top-level-await.glb');
    await execCLI('importManifoldTopLevelAwait.mjs', outfile);
    const glb = await fs.readFile(outfile);
    expect(glb.toString('ascii', 0, 4)).toBe('glTF');
  });

  test.each([
    [
      'a relative path without a leading ./',
      'fixtures/importManifoldTopLevelAwait.mjs'
    ],
    [
      'an absolute path',
      path.resolve(
          import.meta.dirname, 'fixtures/importManifoldTopLevelAwait.mjs')
    ],
  ])('Find a script using top-level await by %s', async (_, infile) => {
    const outfile = path.join(resultPath, 'top-level-await-path.glb');
    await fs.rm(outfile, {force: true});
    await execFile(
        process.execPath, ['../bin/manifold-cad', infile, outfile],
        {cwd: import.meta.dirname});
    const glb = await fs.readFile(outfile);
    expect(glb.toString('ascii', 0, 4)).toBe('glTF');
  });

  test('Fail to build a known-bad model', async () => {
    await expect(execCLI('unitSphereNoManifoldImport.mjs'))
        .rejects.toThrow('Manifold is not defined');
  });

  test('Resolve paths from where npx was started', async () => {
    // npx runs from the package root and leaves the start directory in
    // INIT_CWD.
    const root = path.resolve(import.meta.dirname, '..');
    const args =
        ['bin/manifold-cad', 'unitSphere.mjs', `${resultPath}/npx.glb`];
    const env = {
      ...process.env,
      npm_command: 'exec',
      npm_package_json: path.join(root, 'package.json'),
      INIT_CWD: path.resolve(import.meta.dirname, './fixtures')
    };
    await expect(execFile(process.execPath, args, {cwd: root, env}))
        .resolves.toBeDefined();
  });

  test('Say the input file is missing instead of fetching it', async () => {
    await expect(execCLI('missing.ts')).rejects.toMatchObject({
      code: 1,
      stderr: expect.stringMatching(/Cannot find .*missing\.ts/)
    });
  });

  test('Report a runtime error at its place in the script', async () => {
    const error = await execCLI('generateReferenceError.mjs').catch(e => e);
    expect(error.code).toBe(1);
    expect(error.stderr)
        .toMatch(
            /^ReferenceError: fail is not defined\n\s+at dostuff \(.*generateReferenceError\.mjs:5:7\)/);
    // Not a stack through the CLI and the worker.
    expect(error.stderr).not.toMatch(/worker\.js|commander|bin\/manifold-cad/);
  });

  test('Report a syntax error in an imported file once, at its line', async () => {
    const error = await execCLI('syntaxErrorImport.mjs').catch(e => e);
    expect(error.code).toBe(1);
    expect(error.stderr.trim())
        .toMatch(
            /^BundlerError: Unexpected ";"\n\s+at .*syntaxErrorHelper\.mjs:3:21$/);
  });

  test.each([
    [
      'unitSphereNoManifoldImport.mjs', 'Import it by adding `import {Manifold}'
    ],
    ['glMatrixNoImport.mjs', 'Import it by adding `import * as glMatrix'],
  ])('Keep the import hint for %s', async (infile, hint) => {
    const error = await execCLI(infile).catch(e => e);
    expect(error.code).toBe(1);
    expect(error.stderr).toMatch(/^ReferenceError: /);
    expect(error.stderr).toContain(hint);
    expect(error.stderr).toMatch(new RegExp(`\\n\\s+at .*${infile}:1:16`));
  });

  test('Exit after an error even with a timer running', async () => {
    const error = await execFile(
                      process.execPath,
                      [
                        '../bin/manifold-cad', './fixtures/throwWithTimer.mjs',
                        `${resultPath}/throwWithTimer.glb`
                      ],
                      {cwd: import.meta.dirname, timeout: 30000})
                      .catch(e => e);
    expect(error.killed).toBe(false);
    expect(error.code).toBe(1);
    expect(error.stderr).toMatch(/^Error: failed with a timer running/);
  });

  test('Report an unsupported output format without a stack', async () => {
    const error = await execCLI('unitSphere.mjs', `${resultPath}/sphere.xyz`)
                      .catch(e => e);
    expect(error.code).toBe(1);
    expect(error.stderr.trim())
        .toMatch(/^Error: Unsupported format .*sphere\.xyz/);
    expect(error.stderr).not.toMatch(/\n\s+at /);
  });

  test.each(['manifoldErrorEager.mjs', 'manifoldErrorLazy.mjs'])(
      'Exit with an error when %s has a ManifoldError', async infile => {
        await expect(execCLI(infile)).rejects.toMatchObject({
          code: 1,
          stderr: expect.stringMatching(/ManifoldError/)
        });
      });
});
