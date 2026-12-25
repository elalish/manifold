// vite.config.js
import {execFileSync, execSync} from 'child_process'
import {existsSync, readFileSync} from 'fs'
import {resolve} from 'path'
import {defineConfig, normalizePath} from 'vite'
import viteBundleAnalyzer from 'vite-bundle-analyzer';
import {viteStaticCopy} from 'vite-plugin-static-copy'

// The editor shows the library version and the commit it was built from.
const {version} =
    JSON.parse(readFileSync(resolve(__dirname, '../../package.json'), 'utf8'));
let commit = '';
try {
  commit = execSync(
               'git rev-parse HEAD',
               {cwd: __dirname, stdio: ['ignore', 'pipe', 'ignore']})
               .toString()
               .trim();
} catch {
  // Not built from a git checkout.
}

// Each released major's runtime: its worker, manifold.wasm and types, copied
// from npm (aliases in package.json) into runtime/v<major>/. Drop a major here
// to remove it from this build.
const runtimes = {
  3: [
    'manifold-3d-v3/dist/worker.bundled.js',
    'manifold-3d-v3/manifold.wasm',
    'manifold-3d-v3/dist/manifoldCAD.d.ts',
    'manifold-3d-v3/dist/manifoldCADGlobals.d.ts',
  ],
  4: [
    'manifold-cad-v4/dist/worker.bundled.js',
    'manifold-3d-v4/manifold.wasm',
    'manifold-cad-v4/dist/manifoldCAD.d.ts',
    'manifold-cad-v4/dist/manifoldCADGlobals.d.ts',
  ],
};

// Every runtime uses the editor's esbuild.wasm, which esbuild only accepts
// from its own version.
const esbuildVersion =
    JSON.parse(readFileSync(
                   resolve(__dirname, 'node_modules/esbuild-wasm/package.json'),
                   'utf8'))
        .version;
// Each runtime's examples: a folder whose examples.json lists the menu, in
// order, as [{name, file}]. A release's come from the package its worker comes
// from when that has them, else from runtimes/v<major>/examples/. alpha's are
// manifold-cad's own.
const examples = {
  alpha: resolve(__dirname, 'node_modules/manifold-cad/examples'),
};
// Each release's version, from the package its worker comes from.
const releases = {};
for (const [major, [worker]] of Object.entries(runtimes)) {
  const packageDir = resolve(__dirname, 'node_modules', worker.split('/')[0]);
  releases[major] =
      JSON.parse(readFileSync(resolve(packageDir, 'package.json'), 'utf8'))
          .version;
  examples[major] = existsSync(resolve(packageDir, 'examples/examples.json')) ?
      resolve(packageDir, 'examples') :
      resolve(__dirname, `runtimes/v${major}/examples`);
  const bundled =
      readFileSync(resolve(__dirname, 'node_modules', worker), 'utf8')
          .match(/Host version "\$\{"([^"]+)"\}"/)
          ?.[1];
  if (bundled !== esbuildVersion) {
    throw new Error(
        `The v${major} runtime bundles esbuild ${
            bundled}, but the editor has esbuild-wasm ${esbuildVersion}. ` +
        `Keep esbuild-wasm at ${bundled}, or give the v${
            major} runtime its own esbuild.wasm.`);
  }
}

// A first visit opens the newest release's first example, and shows its model
// before anything can run. That release's own command line tool makes it here.
const newest = Object.keys(runtimes).at(-1);
const [{file: firstExample}] = JSON.parse(
    readFileSync(resolve(examples[newest], 'examples.json'), 'utf8'));
execFileSync(process.execPath, [
  resolve(
      __dirname, 'node_modules', runtimes[newest][0].split('/')[0],
      'bin/manifold-cad'),
  resolve(examples[newest], firstExample),
  resolve(__dirname, 'public/first-model.glb'),
]);

export default defineConfig({
  define: {
    __MANIFOLD_VERSION__: JSON.stringify(version),
    __MANIFOLD_COMMIT__: JSON.stringify(commit),
    // {major: package version}, oldest first.
    __RUNTIMES__: JSON.stringify(releases),
  },
  worker: {format: 'es'},
  // Relative so a build works from any path.
  base: './',
  server: {
    // `npm run dev`
    headers: {
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Opener-Policy': 'same-origin',
    },
    fs: {allow: [resolve(__dirname, '..')]}
  },
  preview: {
    // `npm run preview`
    headers: {
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Opener-Policy': 'same-origin',
    },
  },
  plugins: [
    viteStaticCopy({
      targets: [
        // If type declaration files are missing, the web editor can't
        // load them, and type validation won't work for our core modules.
        {
          src: './node_modules/manifold-cad/dist/manifoldCAD.d.ts',
          dest: './',  // Targets are relative to 'dist'.
        },
        {
          src: './node_modules/manifold-cad/dist/manifoldCADGlobals.d.ts',
          dest: './',
        },
        ...Object.entries(runtimes).flatMap(
            ([major, files]) => files.map(file => ({
                                            src: `./node_modules/${file}`,
                                            dest: `./runtime/v${major}/`,
                                          }))),
        // The editor loads a runtime's menu as one file, [{name, source}].
        ...Object.entries(examples).map(
            ([version, dir]) => ({
              // Absolute, so with / for the plugin's glob on Windows too.
              src: normalizePath(resolve(dir, 'examples.json')),
              dest: version === 'alpha' ? './' : `./runtime/v${version}/`,
              transform: (content, menu) => {
                const entries = JSON.parse(content);
                if (!entries.length) {
                  throw new Error(`${menu} lists no examples.`);
                }
                for (const [i, {name, file}] of entries.entries()) {
                  if (typeof name !== 'string' || !name ||
                      typeof file !== 'string' || !file) {
                    throw new Error(
                        `${menu} entry ${i + 1} needs a name and a file.`);
                  }
                }
                const names = entries.map(({name}) => name);
                const twice =
                    names.find((name, i) => names.indexOf(name) !== i);
                if (twice !== undefined) {
                  throw new Error(`${menu} lists '${twice}' twice.`);
                }
                return JSON.stringify(entries.map(({name, file}) => {
                  const script = resolve(dir, file);
                  if (!existsSync(script)) {
                    throw new Error(`${menu} lists ${file}, which is missing.`);
                  }
                  return {name, source: readFileSync(script, 'utf8')};
                }));
              },
            })),
      ],
    }),
    process.env.ANALYZE ? viteBundleAnalyzer() : null
  ].filter(Boolean),
  resolve: {
    alias: {
      path: resolve(
          __dirname,
          './node_modules/rollup-plugin-node-polyfills/polyfills/path.js')
    }
  },
  build: {
    target: 'esnext',
    sourcemap: 'hidden',
    rollupOptions: {
      input: {
        manifoldCAD: resolve(__dirname, 'index.html'),
      },
      output: {
        entryFileNames: `assets/[name].js`,
        chunkFileNames: `assets/[name].js`,
        assetFileNames: `assets/[name].[ext]`
      }
    }
  },
})
