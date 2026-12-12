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

import {exec} from 'child_process';
import * as fs from 'node:fs/promises';
import * as path from 'path';
import {promisify} from 'util';
import {expect, test} from 'vitest';

const packageDir = path.resolve(import.meta.dirname, '..');

// The editor takes a release's examples from its package.
test('The package ships its examples, without their models', async () => {
  // Through a shell, since Windows runs npm as npm.cmd.
  const {stdout} = await promisify(exec)(
      'npm pack --dry-run --json --ignore-scripts', {cwd: packageDir});
  const packed = JSON.parse(stdout)[0].files.map(
      ({path}: {path: string}) => path.replaceAll('\\', '/'));
  const menu = JSON.parse(await fs.readFile(
      path.resolve(packageDir, 'examples/examples.json'), 'utf8'));
  expect(packed).toContain('examples/examples.json');
  for (const {file} of menu) expect(packed).toContain(`examples/${file}`);
  expect(packed.filter((file: string) => file.startsWith('examples/models/')))
      .toEqual([]);
}, 60000);
