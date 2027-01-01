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

/**
 * Script parameters.
 *
 * A script declares parameters by exporting a function with a `params`
 * property, the shape made by `defineParams()` from
 * `@cadit-app/script-params`.  Nothing else in a script is exposed.
 *
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Core
 */

export type ParamValue = number|boolean|string;

/**
 * A parameter that a user interface can offer a control for.  It holds only
 * plain data, so that it can be posted from a worker.
 */
export interface Param {
  name: string;
  label: string;
  description?: string;
  type: 'number'|'integer'|'boolean'|'choice';
  default: ParamValue;
  min?: number;
  max?: number;
  step?: number;
  options?: Array<{value: ParamValue, label: string}>;
}

/** What a script declares, as read by {@link readParams}. */
export interface DeclaredParams {
  /** The parameters to offer a control for, in order. */
  params: Param[];
  /** The default of every parameter, with a control or not. */
  defaults: Record<string, unknown>;
  /** Why each of the other parameters has no control. */
  problems: string[];
}

// The names CADit uses for each type.
const types = new Map<string, Param['type']>([
  ['number', 'number'],
  ['float', 'number'],
  ['slider', 'number'],
  ['int', 'integer'],
  ['boolean', 'boolean'],
  ['switch', 'boolean'],
  ['checkbox', 'boolean'],
  ['choice', 'choice'],
  ['radio', 'choice'],
]);

// The types a choice can offer.
const valueTypes = new Set(['string', 'number', 'boolean']);

/** Why a value doesn't fit a parameter, or null if it does. */
export function paramProblem(param: Param, value: unknown): string|null {
  const {type, min, max, options} = param;
  if (type === 'boolean') {
    return typeof value === 'boolean' ? null : 'must be true or false';
  }
  if (type === 'choice') {
    return options!.some(option => option.value === value) ?
        null :
        `must be one of ${options!.map(option => option.value).join(', ')}`;
  }
  if (!Number.isFinite(value)) return 'must be a number';
  if (type === 'integer' && !Number.isInteger(value)) {
    return 'must be a whole number';
  }
  if (min !== undefined && value as number < min) {
    return `must be at least ${min}`;
  }
  if (max !== undefined && value as number > max) {
    return `must be at most ${max}`;
  }
  return null;
}

/** A declaration as plain data, or why it can't have a control. */
function readParam(name: string, def: any): Param|string {
  const type = types.get(def.type);
  if (!type) return `its type is ${def.type}`;
  const param: Param =
      {name, label: String(def.label ?? name), type, default: def.default};
  if (def.description) param.description = String(def.description);

  if (type === 'number' || type === 'integer') {
    for (const key of ['min', 'max', 'step'] as const) {
      if (def[key] === undefined) continue;
      if (!Number.isFinite(def[key])) return `its ${key} must be a number`;
      param[key] = def[key];
    }
  } else if (type === 'choice') {
    if (!Array.isArray(def.options)) return 'its options must be a list';
    const options: NonNullable<Param['options']> =
        def.options.map((option: any) => {
          const value = option?.value ?? option;
          return {value, label: String(option?.label ?? value)};
        });
    if (!options.every(({value}) => valueTypes.has(typeof value))) {
      return 'its options must be text, numbers or true and false';
    }
    param.options = options;
  }
  const problem = paramProblem(param, param.default);
  return problem ? `its default ${problem}` : param;
}

/**
 * Read the parameters that a script's default export declares, or null if it
 * declares none.
 *
 * A declaration that can't have a control, because of its type or a mistake in
 * it, is no reason to stop a script that runs without one.
 */
export function readParams(model: unknown): DeclaredParams|null {
  const declared = typeof model === 'function' && (model as any).params;
  const defs = Object.entries<any>(declared || {})
                   .filter(([, def]) => typeof def?.type === 'string');
  if (!defs.length) return null;

  const params: Param[] = [];
  const defaults: Record<string, unknown> = {};
  const problems: string[] = [];
  for (const [name, def] of defs) {
    // Without one, such as for a group of other parameters, defineParams()
    // makes its own.
    if (def.default !== undefined) defaults[name] = def.default;
    const param = readParam(name, def);
    if (typeof param === 'string') {
      problems.push(`Parameter "${name}" has no control: ${param}.`);
    } else {
      params.push(param);
    }
  }
  return {params, defaults, problems};
}

/**
 * The argument for a script's default export: the values given, and the
 * defaults for the rest.  A value that doesn't fit throws, rather than making a
 * different model than the one asked for.  Names without a control are ignored,
 * as a script may have dropped them since.
 */
export function applyParams(
    {params, defaults}: DeclaredParams,
    values: Record<string, unknown> = {}): Record<string, unknown> {
  const result = {...defaults};
  for (const param of params) {
    const {name} = param;
    if (!Object.hasOwn(values, name)) continue;
    const problem = paramProblem(param, values[name]);
    if (problem) {
      throw new Error(
          `Parameter "${name}" is ${values[name]}, but ${problem}.`);
    }
    result[name] = values[name];
  }
  return result;
}
