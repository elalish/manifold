// vite.config.js
import {execSync} from 'child_process'
import {existsSync, readFileSync} from 'fs'
import {resolve} from 'path'
import {defineConfig} from 'vite'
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
// from npm (aliases in package.json) into runtime/v<major>/, and its examples
// in runtimes/v<major>/examples.js. Drop a major here to retire it.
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
// Each release's version, from the package its worker comes from.
const releases = {};
for (const [major, [worker]] of Object.entries(runtimes)) {
  const packageJson =
      resolve(__dirname, 'node_modules', worker.split('/')[0], 'package.json');
  releases[major] = JSON.parse(readFileSync(packageJson, 'utf8')).version;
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
  if (!existsSync(resolve(__dirname, `runtimes/v${major}/examples.js`))) {
    throw new Error(`The v${major} runtime has no examples.`);
  }
}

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
