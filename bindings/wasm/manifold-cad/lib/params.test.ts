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

import {afterEach, expect, suite, test} from 'vitest';

import {type Param, readParams} from './params.ts';
import {cleanup, evaluate} from './worker.ts';

afterEach(() => cleanup());

// A script that attaches its parameters by itself.
const attach = (params: string, main: string) => `
import {Manifold} from 'manifold-cad/manifoldCAD';
export default Object.assign(${main}, {params: ${params}});`;

// The shape that defineParams() makes, without fetching the package.
const define = (params: string, main: string) => `
import {Manifold} from 'manifold-cad/manifoldCAD';
const params = ${params};
const defaults = Object.fromEntries(
    Object.entries(params).map(([name, def]) => [name, def.default]));
const main = ${main};
export default Object.assign(p => main({...defaults, ...p}), {params});`;

const boxParams = `{
  x: {type: 'number', default: 10, min: 5, max: 20, step: 5},
  n: {type: 'int', default: 1, min: 1},
  tall: {type: 'switch', default: false, label: 'Tall?'},
  kind: {type: 'choice', default: 'a', options: ['a', {value: 'b', label: 'B'}]},
  note: {type: 'text', default: 'as declared'},
}`;
const boxMain = `({x, n, tall, kind, note}) => {
  if (note !== 'as declared') throw new Error('lost its default');
  return Manifold.cube([x, kind === 'b' ? 2 : 1, tall ? 50 : n]);
}`;
const box = define(boxParams, boxMain);

// The parameters a script reports, and the size of its model in mm.
async function make(code: string, params?: Record<string, unknown>) {
  let declared: Param[] = [];
  const doc = await evaluate(code, {params, onParams: p => declared = p});
  const position =
      doc.getRoot().listMeshes()[0].listPrimitives()[0].getAttribute(
          'POSITION')!;
  const min = position.getMin([]);
  const size = position.getMax([]).map((max, i) => max - min[i]);
  return {declared, size: size.map(length => +length.toFixed(3))};
}

suite('Script parameters', () => {
  test('are described with plain data, in order', async () => {
    const {declared} = await make(box);
    expect(structuredClone(declared)).toEqual([
      {
        name: 'x',
        label: 'x',
        type: 'number',
        default: 10,
        min: 5,
        max: 20,
        step: 5
      },
      {name: 'n', label: 'n', type: 'integer', default: 1, min: 1},
      {name: 'tall', label: 'Tall?', type: 'boolean', default: false},
      {
        name: 'kind',
        label: 'kind',
        type: 'choice',
        default: 'a',
        options: [{value: 'a', label: 'a'}, {value: 'b', label: 'B'}]
      },
    ]);
  });

  test.each([
    ['defineParams()', box],
    ['attached params', attach(boxParams, boxMain)],
  ])('with %s, get the values given or their default', async (_, code) => {
    expect((await make(code)).size).toEqual([10, 1, 1]);
    expect((await make(code, {x: 7.5})).size).toEqual([7.5, 1, 1]);
    expect((await make(code, {x: 20, kind: 'b', tall: true})).size).toEqual([
      20, 2, 50
    ]);
    // A script may have dropped a parameter since its value was set.
    expect((await make(code, {gone: 3, note: 'x'})).size).toEqual([10, 1, 1]);
  });

  test.each([
    [{x: 4}, 'Parameter "x" is 4, but must be at least 5.'],
    [{x: 21}, 'Parameter "x" is 21, but must be at most 20.'],
    [{x: NaN}, 'Parameter "x" is NaN, but must be a number.'],
    [{x: '10'}, 'Parameter "x" is 10, but must be a number.'],
    [{n: 1.5}, 'Parameter "n" is 1.5, but must be a whole number.'],
    [{tall: 1}, 'Parameter "tall" is 1, but must be true or false.'],
    [{kind: 'c'}, 'Parameter "kind" is c, but must be one of a, b.'],
  ])('reject %o, after they are described', async (params, message) => {
    let declared: Param[] = [];
    await expect(evaluate(box, {params, onParams: p => declared = p}))
        .rejects.toThrow(message);
    expect(declared.length).toBe(4);
  });

  test.each([
    [{type: 'image', default: null}, 'its type is image'],
    [{type: 'number', default: 1, min: 5}, 'its default must be at least 5'],
    [{type: 'number', default: 9, max: 5}, 'its default must be at most 5'],
    [{type: 'number'}, 'its default must be a number'],
    [{type: 'number', default: 1, max: '5'}, 'its max must be a number'],
    [{type: 'choice', default: 'a'}, 'its options must be a list'],
    [
      {type: 'choice', default: 'a', options: ['b']},
      'its default must be one of b'
    ],
    [
      {type: 'choice', default: 'a', options: ['a', null, () => {}]},
      'its options must be text, numbers or true and false'
    ],
  ])('have no control when declared as %o', (def, reason) => {
    const declared = readParams(Object.assign(
        () => {}, {params: {x: def, y: {type: 'int', default: 2}}}))!;
    expect(declared.params.map(({name}) => name)).toEqual(['y']);
    expect(declared.defaults)
        .toEqual({...('default' in def ? {x: def.default} : {}), y: 2});
    expect(declared.problems).toEqual([
      `Parameter "x" has no control: ${reason}.`
    ]);
  });

  test('without a control do not stop the script', async () => {
    const code = attach(
        `{x: {type: 'number', default: 3, min: 5}}`,
        `({x}) => Manifold.cube(x)`);
    expect(await make(code)).toEqual({declared: [], size: [3, 3, 3]});
  });

  test('are not made from anything else in a script', async () => {
    const start = `import {Manifold} from 'manifold-cad/manifoldCAD';\n`;
    const main = '(...args) => Manifold.cube(1 + args.length)';
    for (const code
             of [`export const params = {x: {type: 'number', default: 1}};
export default Manifold.cube(1);`,
                 `export default ${main};`,
                 `export default Object.assign(${main}, {params: {x: 5}});`,
                 `export default Object.assign(${main}, {params: 'x'});`]) {
      expect(await make(start + code, {
        x: 5
      })).toEqual({declared: [], size: [1, 1, 1]});
    }
  });
});
