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

/**
 * The bundler resolves files and modules at load time, bundles them, and allows
 * the manifoldCAD runtime to provide objects (like manifold itself) and
 * properties (such as `import.meta.url`).
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Core
 */

import resolve from '@jridgewell/resolve-uri';
import convert from 'convert-source-map';
import * as esbuild from 'esbuild-wasm';
import MagicString from 'magic-string';
import {transform} from 'sucrase';

import {BundlerError, FetchError} from './error.ts';
import {fetchWithRetry, isNode} from './util.ts';

let esbuildWasmUrl: string|null = null;
let esbuildHasOwnWorker: boolean = false;

export const setWasmUrl = (url: string) => {
  esbuildWasmUrl = url;
};

export const setHasOwnWorker = (x: boolean) => {
  esbuildHasOwnWorker = x;
};

/**
 * These content delivery networks provide NPM modules as ES modules,
 * whether they were published that way or not.
 */
export const cdnUrlHelpers: {[key: string]: (specifier: string) => string} = {
  'esm.sh': (specifier) => `https://esm.sh/${specifier}`,
  'jsDelivr': (specifier) => `https://cdn.jsdelivr.net/npm/${specifier}/+esm`,
  'skypack': (specifier) => `https://cdn.skypack.dev/${specifier}`
};

const cdnUrl = (specifier: string, jsCDN?: string) => {
  if (!jsCDN) return specifier;
  const helper = cdnUrlHelpers[jsCDN];
  return helper ? helper(specifier) : `${jsCDN}${specifier}`;
};

export interface BundlerOptions {
  jsCDN?: string;
  fetchRemotePackages?: boolean;
  filename?: string;
  files?: Record<string, string>;
  resolveDir?: string;
}

const ManifoldCADExportMatch = /^manifold-(3d|cad)\/manifoldCAD(.ts|.js)?$/;
const manifoldCADExportNames = [
  // Manifold classes.
  'Mesh', 'Mesh64', 'Manifold', 'ManifoldError', 'CrossSection',
  'MIN_RELATIVE_PRECISION',
  // Manifold methods.
  'triangulate', 'segmentsFor', 'forDivisions', 'version',

  // Scene builder exports.
  'show', 'only', 'setMaterial',
  // GLTFNode and utilities.
  'GLTFNode', 'getGLTFNodes', 'resetGLTFNodes', 'VisualizationGLTFNode',
  'CrossSectionGLTFNode',
  // Import
  'importModel', 'importManifold',
  // Animation.
  'getAnimationDuration', 'getAnimationFPS', 'getAnimationMode',
  'setMorphStart', 'setMorphEnd',

  // ManifoldCAD specific exports.
  'isManifoldCAD'
];

const insertMetaData =
    (text: string, sourceUrl?: string, source?: string) => {
      if (sourceUrl) {
        const st = new MagicString(text);
        // Quote the url, so a Windows path can't add escape sequences.
        st.prepend(`const _import_meta_url=_manifold_runtime_url ?? ${
            JSON.stringify(sourceUrl)};\n`);

        // Name the source, so stack traces can say which file an error is in.
        const map = st.generateMap({hires: true, source});
        return `${st.toString()}\n//# sourceMappingURL=${map.toUrl()}`;
      };
      return text;
    }

/**
 * This is a plugin for esbuild that has three functions:
 *   * It resolves NPM packages to urls served by various CDNs.
 *   * It fetches imports from http/https urls.
 *   * It provides evaluation context to npm packages.
 *
 * ManifoldCAD libraries can include `manifold-cad/manifoldCAD` (or the older
 * `manifold-3d/manifoldCAD`) to get access to the evaluator context.  Outside
 * of the evaluator, this involves importing a module.  Inside the evaluator,
 * imports are in the global namespace.  The imported module will not be able to
 * see the actual evaluator context.  Here, we will swap it out for an object we
 * will inject at evaluation time.
 */
export const esbuildManifoldPlugin = (options: BundlerOptions = {}):
                                         esbuild.Plugin => ({
  name: 'esbuild-manifold-plugin',
  async setup(build) {
    let manifoldCADExportPath: string|null = null;
    // `manifold-cad` is the package name since v4; `manifold-3d` keeps older
    // models working.
    const manifoldCADExportURLMatch =
        /manifold-(3d|cad)(@[0-9.]+)?\/manifoldCAD/

    if (isNode()) {
      // We only need to check against the local manifoldCAD context on disk if
      // we happen to be running in node.  Truthfully, this is really only
      // necessary in development.  End users will almost always import
      // `manifold-cad/manifoldCAD` instead of `some/path/to/manifoldCAD`.
      (async () => {
        const {resolve, dirname} = await import('node:path');
        const {fileURLToPath} = await import('node:url');
        const dir = ('string' == typeof __dirname && __dirname) ||
            ('string' == typeof import.meta?.dirname && import.meta.dirname) ||
            dirname(fileURLToPath(import.meta.url));
        manifoldCADExportPath = resolve(dir, './manifoldCAD.ts');
      })();
    }

    let entrypoint: string|null = null;
    // Try to resolve local files.  If we can't, blindly resolve them to a CDN.
    build.onResolve({filter: /.*/}, async (args) => {
      // Avoid loops.
      if (args.pluginData !== undefined) return null;

      // Skip a few cases handled elsewhere.
      if (args.namespace === 'http-url') return null;
      if (args.path.match(/^https?:\/\//)) return null;

      if (!entrypoint && args.kind === 'entry-point') {
        entrypoint = resolve(args.path, args.resolveDir + '/');
      }

      // Is this a manifoldCAD context import?
      // FIXME resolve path here too.
      const pluginData = {
        toplevel: args.importer === entrypoint ||
            args.importer === options.filename || args.importer === '<stdin>',
      };
      if (args.path.match(ManifoldCADExportMatch)) {
        return {namespace: 'manifold-cad-globals', path: args.path, pluginData};
      }

      // Is this a virtual file?
      const files = options.files;
      if (files) {
        const resolved = /^\.\.?\//.test(args.path) ?
            resolve(args.path, args.importer || '<stdin>') :
            args.path;
        const path = [resolved, resolved.replace(/^\.\//, ''), args.path].find(
            path => Object.hasOwn(files, path));
        if (path !== undefined) {
          if (args.kind === 'entry-point') entrypoint = path;
          return {namespace: 'virtual-file', path};
        }
      }

      // Try esbuilds' resolver first.
      const result = await build.resolve(args.path, {
        resolveDir: args.resolveDir,
        kind: 'import-statement',
        pluginData: {resolveDir: options.resolveDir}
      });

      // We found a local file!
      if (result.errors.length === 0) {
        if (manifoldCADExportPath && manifoldCADExportPath === result.path) {
          // It resolved to our local manifoldCAD context.
          return {
            namespace: 'manifold-cad-globals',
            path: args.path,
            pluginData
          };
        }
        result.pluginData = {
          resolveDir: args.resolveDir.endsWith('/') ? args.resolveDir :
                                                      `${args.resolveDir}/`
        };
        return result;
      }

      // An entry point is a local file, never a package.
      if (args.kind === 'entry-point') {
        return {errors: [{text: `Cannot find ${args.path}`}]};
      }

      // A relative or absolute path names a script or file, never a package.
      // Don't look it up on the CDN, where it could load an unrelated package
      // with the same name.
      if (/^\.{0,2}\//.test(args.path)) return null;

      // Built in resolver failed.  Are we fetching remote packages?
      if (options.fetchRemotePackages !== false && options.jsCDN) {
        return {
          path: cdnUrl(args.path, options.jsCDN),
          namespace: 'http-url',
        };
      }

      // Okay fine.  I give up.
      return null;
    });

    // Instead of loading manifoldCAD.ts, insert an instantiated copy.
    // The global variables enabling this are set by the worker.
    build.onLoad(
        {filter: /.*/, namespace: 'manifold-cad-globals'},
        (args): esbuild.OnLoadResult => {
          // This is a string replace.
          const globals = args.pluginData?.toplevel ?
              '_manifold_cad_top_level' :
              '_manifold_cad_library';
          return {
            // Type hinting isn't necessary.  Only esbuild will see the swap,
            // and it doesn't do type validation.
            contents: `export const {${manifoldCADExportNames}} = ${globals};`,
          };
        });

    // Unless disabled, handle HTTP/HTTPs urls.
    if (options.fetchRemotePackages !== false) {
      // Resolve absolute urls.
      build.onResolve({filter: /^https?:\/\//}, args => {
        return {path: args.path, namespace: 'http-url'};
      });

      // Resolve relative http urls into absolute urls.
      build.onResolve({filter: /.*/, namespace: 'http-url'}, args => {
        const path = new URL(args.path, args.importer).toString();

        // Is this a manifoldCAD context import from a remote package?
        // e.g.: `/npm/manifold-cad/manifoldCAD/+esm`
        if (path.match(manifoldCADExportURLMatch)) {
          const response = {
            path,
            namespace: 'manifold-cad-globals',
            pluginData: {toplevel: false}
          };
          return response;
        }

        return {path, namespace: 'http-url'};
      });

      // Fetch urls.
      build.onLoad({filter: /.*/, namespace: 'http-url'}, async (args) => {
        try {
          const response = await fetchWithRetry(args.path);
          return {contents: await response.text()};
        } catch (err) {
          if (err instanceof FetchError) {
            return {errors: [{text: err.message}]};
          }
          throw err;
        }
      });
    }

    // Virtual files.
    build.onLoad(
        {filter: /.*/, namespace: 'virtual-file'},
        (args): esbuild.OnLoadResult => {
          const text = (options.files!)[args.path];

          const contents = insertMetaData(
              text, `file://${args.path}`, args.path.replace(/^\.\//, ''));
          const loader = (args.path.match(/\.js$/)) ? 'js' : 'ts';
          return {contents, loader};
        });

    // Finally, local files.
    build.onLoad(
        {filter: /.(ts|js)$/}, async(args): Promise<esbuild.OnLoadResult> => {
          const fs = await import('node:fs/promises');
          const {pathToFileURL} = await import('node:url');
          const text = await fs.readFile(args.path, 'utf8');

          const contents = insertMetaData(text, pathToFileURL(args.path).href);
          const loader = (args.path.match(/\.js$/)) ? 'js' : 'ts';
          return {contents, loader};
        });
  },
});

const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;

/**
 * Prepare a model that needs nothing but manifoldCAD.  There is nothing to
 * bundle then, only types to remove, so it doesn't have to wait for the 13 MB
 * of esbuild.
 *
 * @returns null if the model needs esbuild.  That includes any model with an
 * error, as esbuild is better at explaining it.
 */
export function transpileCode(
    code: string, filename: string = '<stdin>'): string|null {
  // Nothing below would stop at a dynamic import, and `_out` is used there.
  if (/\bimport\s*[(/]|\b_out\b/.test(code)) return null;
  try {
    const filePath = encodeURI(filename);
    const {code: js, sourceMap} = transform(code, {
      transforms: ['typescript'],
      disableESTransforms: true,
      filePath,
      sourceMapOptions: {compiledFilename: filePath}
    });
    // Sucrase leaves out namespaces.
    const countNamespaces = (text: string) =>
        text.match(/\b(namespace|module)\b/g)?.length;
    if (countNamespaces(js) !== countNamespaces(code)) return null;

    // Blank out the import, and catch the default export.  Nothing moves, so
    // the source map stays right.
    const names: string[] = [];
    const model =
        js.replace(
              /^import\s*{([^}]*)}\s*from\s*(['"])(.*?)\2/gm,
              (statement, list, _quote, path) => {
                if (!ManifoldCADExportMatch.test(path)) return statement;
                names.push(
                    ...list.split(',').map((name: string) => name.trim()));
                return statement.replace(/./g, ' ');
              })
            .replace(
                /^export default (?!\s*(async\s+)?function\b|\s*class\b)/m,
                '_out.default = ');
    if (!names.every(
            name => !name ||
                manifoldCADExportNames.includes(name.split(/\s/)[0]))) {
      return null;
    }

    // Like esbuild's, the result runs in strict mode.  The block keeps the
    // names of the model apart from those of the worker, such as `module`.
    // Each `;` in the source map skips a line before the model.
    const imports = names.join().replace(/\s+as\s+/g, ':');
    const map = {...sourceMap, mappings: `;;${sourceMap!.mappings}`};
    const transpiled = [
      '"use strict";',
      `const _out = module.exports, {${imports}} = _manifold_cad_top_level; {`,
      model, '}', convert.fromObject(map).toComment()
    ].join('\n');

    // This throws if there is an error that Sucrase didn't notice, or anything
    // left that needs esbuild, such as another import.
    new AsyncFunction(transpiled);
    // A function can return, but a model can't.  Neither can a static block, so
    // this throws then.  It can't await either, and `void` stands in for that.
    // Only esbuild can `require()`.  `import.meta` stands in for it, as that
    // throws too, but not in a comment or a string, or as `x.require`.
    const check = model.replace(/\bawait\b/g, 'void')
                      .replace(/\brequire\b/g, 'import.meta');
    new Function(`(class {static {${check}\n}})`);
    return transpiled;
  } catch {
    return null;
  }
}

let esbuild_initialized: boolean = false;
const getEsbuildConfig =
    async(options: BundlerOptions = {}): Promise<esbuild.BuildOptions> => {
  if (!esbuild_initialized) {
    const esbuildOptions: esbuild.InitializeOptions = {};
    if (typeof esbuildWasmUrl === 'string' && esbuildWasmUrl) {
      esbuildOptions.wasmURL = esbuildWasmUrl;
      esbuildOptions.worker = esbuildHasOwnWorker === true;
    }
    await esbuild.initialize(esbuildOptions);
    esbuild_initialized = true;
  }

  return {
    // Create a bundle in memory.
    bundle: true,
    write: false,
    platform: 'neutral',
    treeShaking: false,
    sourcemap: 'inline',
    sourcesContent: false,  // We have the source handy already.
    format: 'cjs',
    // Models are ES modules, which always run in strict mode.
    banner: {js: '"use strict";'},
    logLevel: 'silent',
    plugins: [
      esbuildManifoldPlugin(options),
    ],
    // Some CDN imports will check import.meta.env.  This is only present when
    // generating an ESM bundle.  In other cases, it generates log noise, so
    // let's drop it down a log level.
    logOverride: {'empty-import-meta': 'info'},

    // Define some paths so we can find resources by relative URL.
    define: {
      'import.meta.url': '_import_meta_url',
    }
  };
};

type BundlerInput = {
  entrypoint: string
}|{stdin: esbuild.StdinOptions};

async function bundle(
    input: BundlerInput, options: BundlerOptions): Promise<string> {
  try {
    const config = await getEsbuildConfig(options);
    const entry =
        'entrypoint' in input ? {entryPoints: [input.entrypoint]} : input;
    // esbuild adds a leading `./` to an entry point that is a local file, but
    // build.resolve() doesn't.  Without it, the path names a package.  Record
    // the path esbuild uses, in case we have to resolve it again below.
    let entrypoint: string|undefined;
    const recordEntrypoint: esbuild.Plugin = {
      name: 'record-entrypoint',
      setup(build) {
        build.onResolve({filter: /.*/}, args => {
          if (args.kind === 'entry-point') entrypoint = args.path;
          return null;
        });
      }
    };
    try {
      const built = await esbuild.build({
        ...config,
        ...entry,
        plugins: [recordEntrypoint, ...config.plugins!],
      });
      return built.outputFiles![0].text;
    } catch (error) {
      const failure = error as esbuild.BuildFailure;
      if (!failure?.errors?.length) throw error;
      // Top-level await only needs another format.  Report any other errors.
      failure.errors = failure.errors.filter(
          ({text}) =>
              !text.startsWith('Top-level await is currently not supported'));
      if (failure.errors.length) throw failure;
    }

    // esbuild requires ESM for top-level await. Export through the worker's
    // module object so the generated code still runs in its AsyncFunction.
    const model: esbuild.Plugin = {
      name: 'manifold-model',
      setup(build) {
        build.onResolve({filter: /^manifold:model$/}, args => {
          if (args.namespace === 'model' || args.importer !== '<stdin>') {
            return;
          }
          if (entrypoint !== undefined) {
            // Keep file resolution and the model's top-level CAD context.
            return build.resolve(entrypoint, {
              kind: 'entry-point',
              resolveDir: args.resolveDir,
            });
          }
          return {path: options.filename || '<stdin>', namespace: 'model'};
        });
        if ('stdin' in input) {
          const {contents, resolveDir, loader} = input.stdin;
          build.onLoad(
              {filter: /.*/, namespace: 'model'},
              () => ({contents, resolveDir, loader}));
        }
      }
    };
    const built = await esbuild.build({
      ...config,
      format: 'esm',
      supported: {'import-meta': false},
      plugins: [model, ...config.plugins!],
      stdin: {
        contents: `import * as model from 'manifold:model';
          export {};
          module.exports = model;`,
        resolveDir: 'entrypoint' in input && isNode() ? process.cwd() :
                                                        undefined,
      }
    });
    return built.outputFiles![0].text;
  } catch (error) {
    const failure = error as esbuild.BuildFailure;
    if (failure?.errors?.length) {
      throw new BundlerError(failure);
    }
    throw error;
  }
}

export const bundleFile =
    (entrypoint: string, options: BundlerOptions = {}): Promise<string> =>
        bundle({entrypoint}, {...options, filename: entrypoint});

export const bundleCode =
    async(code: string, options: BundlerOptions = {}): Promise<string> => {
  const transpiled = transpileCode(code, options.filename);
  if (transpiled != null) return transpiled;

  let resolveDir: string|undefined;
  let sourceUrl = `file://${options.filename}`;
  if (isNode() && options.filename) {
    const {dirname} = await import('node:path');
    const {pathToFileURL} = await import('node:url');
    resolveDir = options.resolveDir ?? dirname(options.filename);
    sourceUrl = pathToFileURL(options.filename).href;
  }
  return bundle(
      {
        stdin: {
          contents: insertMetaData(code, sourceUrl),
          sourcefile: options.filename,
          resolveDir,
          loader: 'ts',
        },
      },
      options);
};
