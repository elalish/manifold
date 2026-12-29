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

// ManifoldCAD adds methods to the Manifold class of manifold-3d, and declares
// them by augmenting that module. API Extractor leaves module augmentations
// out of its rollup, so add them to dist/manifoldCAD.d.ts, where manifold-3d
// is bundled, as declarations that merge with the bundled class.

import {appendFileSync, readFileSync} from 'node:fs';

const sources = ['lib/material.d.ts'];
const rollup = 'dist/manifoldCAD.d.ts';

const declarations = sources.map(source => {
  const match = /^declare module 'manifold-3d' \{\n([\s\S]*?)\n\}$/m.exec(
      readFileSync(source, 'utf8'));
  if (!match) throw new Error(`No augmentation of manifold-3d in ${source}.`);
  return match[1]
      .replace(/^ {4}/gm, '')
      .replace(/^interface /gm, 'export declare interface ');
});

appendFileSync(
    rollup,
    '\n// Methods that ManifoldCAD adds to manifold-3d classes.\n' +
        declarations.join('\n') + '\n');
