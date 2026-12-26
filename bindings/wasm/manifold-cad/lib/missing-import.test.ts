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

import {beforeAll, expect, suite, test} from 'vitest';

import * as wasm from './wasm.ts';
import * as worker from './worker.ts';

beforeAll(async () => {
  await wasm.getManifoldModule();
});

const hint = (name: string) => `Import it by adding \`import {${name}}`;

suite('A name that is not defined', () => {
  test('suggests importing it when ManifoldCAD exports it', async () => {
    await expect(worker.evaluate('export default Manifold.cube(1);'))
        .rejects.toThrow(hint('Manifold'));
    await expect(worker.evaluate('export default new VisualizationGLTFNode();'))
        .rejects.toThrow(hint('VisualizationGLTFNode'));
  });

  test('does not suggest an export that only appears in it', async () => {
    for (const name of ['myManifold', 'showLabel', 'wallMesh']) {
      const error = await worker.evaluate(`export default ${name};`)
                        .then(() => null, (e: Error) => e);
      expect(error?.message).toMatch(`${name} is not defined`);
      expect(error?.message).not.toMatch('Import it by adding');
    }
  });
});
