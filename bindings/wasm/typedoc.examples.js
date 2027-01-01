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

// A TypeDoc plugin that adds each region of documents/examples.md to the
// function it is named after: its class, its name and its first parameter. So
// the type definitions stay short, and so do the tooltips of an editor.

import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {CommentTag, Converter, ReflectionKind} from 'typedoc';

const file = fileURLToPath(new URL('documents/examples.md', import.meta.url));

export function load({converter, logger}) {
  const regions = readFileSync(file, 'utf8').matchAll(/#region (\S+)/g);
  const missing = new Set([...regions].map(([, name]) => name));

  // The priority of 1 is for doing this before TypeDoc resolves @include.
  converter.on(Converter.EVENT_CREATE_SIGNATURE, (_, signature) => {
    const {name, parent: owner} = signature.parent;
    const prefix = owner.kindOf(ReflectionKind.Class) ? owner.name + '.' : '';
    const first = signature.parameters?.[0]?.name ?? '';
    const region = `${prefix}${name}(${first})`;
    if (signature.comment && missing.delete(region)) {
      const text = `${file}#${region}`;
      signature.comment.blockTags.push(new CommentTag(
          '@example', [{kind: 'inline-tag', tag: '@include', text}]));
    }
  }, 1);

  converter.on(Converter.EVENT_END, () => {
    for (const region of missing) {
      logger.error(`examples.md: there is no function ${region}`);
    }
  });
}
