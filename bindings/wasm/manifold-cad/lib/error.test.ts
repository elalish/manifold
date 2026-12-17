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


import {expect, test} from 'vitest';

import {getWorkerErrorMessage, RuntimeError} from './error.ts';

const limit = 4 * 1024 ** 3;
const abort = () => new WebAssembly.RuntimeError(
    'Aborted(). Build with -sASSERTIONS for more info.');

test('reports a likely out of memory error near the WASM heap limit', () => {
  expect(getWorkerErrorMessage(abort(), limit))
      .toContain('Likely out of memory');
  expect(getWorkerErrorMessage(new RuntimeError(abort()), limit * 0.95))
      .toContain('Likely out of memory');
});

test('preserves the abort when the heap is small or unknown', () => {
  const error = abort();
  expect(getWorkerErrorMessage(error, limit / 2)).toBe(error.message);
  expect(getWorkerErrorMessage(error)).toBe(error.message);
});

test('preserves unrelated errors even near the WASM heap limit', () => {
  const errors = [
    new Error('Aborted()'),
    new WebAssembly.RuntimeError('unreachable'),
    new WebAssembly.RuntimeError('Aborted(assertion failed)'),
    new ReferenceError('missing variable'),
  ];
  for (const error of errors) {
    expect(getWorkerErrorMessage(error, limit)).toBe(error.message);
  }
});
