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

function formatObject(obj: object): string {
  // Track the chain of objects from the root down to the value being
  // visited, so only true cycles are flagged (not repeated references).
  const ancestors: unknown[] = [];
  return JSON.stringify(
      obj, function(this: unknown, _key: string, value: unknown) {
        // JSON cannot serialize BigInt directly. Keep its full precision and
        // distinguish it from an ordinary number in the displayed log.
        if (typeof value === 'bigint') {
          return value.toString() + 'n';
        }
        if (typeof value !== 'object' || value === null) {
          return value;
        }
        // `this` is the object holding `value`; drop ancestors we have left.
        while (ancestors.length > 0 &&
               ancestors[ancestors.length - 1] !== this) {
          ancestors.pop();
        }
        if (ancestors.includes(value)) {
          return '[Circular]';
        }
        ancestors.push(value);
        return value;
      }, 4);
}

function formatArgument(arg: unknown): string {
  if (arg === null) {
    return 'null';
  } else if (arg === undefined) {
    return 'undefined';
  } else if (typeof arg == 'object') {
    return formatObject(arg);
  } else {
    return (arg as any).toString();
  }
}

export function formatLogArguments(args: unknown[]): string {
  return args.map(formatArgument).join(' ');
}
