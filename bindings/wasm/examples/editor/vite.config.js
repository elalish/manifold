// vite.config.js
import {execSync} from 'child_process'
import {readFileSync} from 'fs'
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

export default defineConfig({
  define: {
    __MANIFOLD_VERSION__: JSON.stringify(version),
    __MANIFOLD_COMMIT__: JSON.stringify(commit),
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
        }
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
