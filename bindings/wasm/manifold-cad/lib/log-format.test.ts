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

import {expect, suite, test} from 'vitest';

import {formatLogArguments} from './log-format.ts';

suite('formatLogArguments', () => {
  test('separates arguments with a space', () => {
    expect(formatLogArguments(['x =', 5])).toBe('x = 5');
  });

  test('prints null as null', () => {
    expect(formatLogArguments([null])).toBe('null');
  });

  test('prints undefined as undefined', () => {
    expect(formatLogArguments([undefined])).toBe('undefined');
  });

  test('preserves nested BigInt values in objects and arrays', () => {
    const value = 9007199254740993n;
    const result = formatLogArguments([{counter: value, nested: [-value, 0n]}]);
    expect(JSON.parse(result)).toEqual({
      counter: '9007199254740993n',
      nested: ['-9007199254740993n', '0n']
    });
  });

  test('does not throw on circular objects', () => {
    const a: any = {};
    a.self = a;
    expect(() => formatLogArguments([a])).not.toThrow();
    expect(formatLogArguments([a])).toContain('[Circular]');
  });

  test('does not mark repeated (non-circular) references', () => {
    const shared = [1, 2];
    expect(formatLogArguments([[shared, shared]])).not.toContain('[Circular]');
  });
});
