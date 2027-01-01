## Local development

First, follow the directions in the root README to get your C++ build environment set up and working for WASM.

To develop the manifoldCAD.org editor as well as our other example pages, run
```
npm run dev
```
which will serve the pages, watch for changes, and automatically rebuild and refresh. This build step doesn't do TS type-checking, so to verify everything is correct (beyond VSCode's TS linting), run
```
npm run build
```
See `package.json` for other useful scripts.

## Bundle Analyzer

To generate a bundle analysis report, run:

On Windows PowerShell:
	$env:ANALYZE=1; npm run build

On Linux/macOS:
	ANALYZE=1 npm run build

This will include the analyzer in the build and output a report.

## Links to models

A shareable link carries a model in its hash: `#v=<version>&<name><code><source>`, where `<name><code><source>` is URI-encoded as a whole, or compressed as described below. The installed app also handles `web+manifoldcad:<payload>` links, where `<payload>` is the same as that hash, so `web+manifoldcad:v=3&Box%3Ccode%3E...` opens the same model as `https://manifoldcad.org/#v=3&Box%3Ccode%3E...`. A payload without `<code>` names an existing script or example, such as `web+manifoldcad:v=3&Intro`.

The compressed form is `#v=<version>&z=<data>`. `<data>` is `<name><code><source>` as UTF-8, not URI-encoded, compressed to the zlib format (`'deflate'` in `CompressionStream`) and written as base64url without padding. Share uses it when it is shorter than the URI-encoded form and the browser can make and copy it; otherwise the link is URI-encoded. The editor opens both forms, so links made before compression keep working. A URI-encoded payload never starts with `z=`, because its `=` would be escaped.

## Script files

Use **Open .mjs…** in the script menu to import one or more scripts. On systems
that support file handling, you can also open `.mjs` files with the installed
ManifoldCAD app. Each file becomes a separate browser copy on the current
runtime. Existing names get a numeric suffix. Review the source before choosing
**Run**. Like other saved scripts, the current script can run on reload.

**Save .mjs…** saves the current editor text, including edits since the last
run. It asks where to save when the browser supports the File System Access
API and downloads a copy otherwise. It does not bundle imported scripts or
record a runtime version. Browser autosave never changes the original file.

## Runtimes

The editor runs each script on a runtime: the worker that bundles and runs it, its `manifold.wasm`, its API types and its examples. `<version>` in a link names the runtime, a major version such as `v=3`, or `v=alpha` for the editor's own build. Released runtimes are copied from npm at build time into `runtime/v<major>/`, see `runtimes` in `vite.config.js`. A runtime's examples are a folder whose `examples.json` lists the menu in order: the package's `examples/` when it ships one, as `manifold-cad` does from 4.1 on, else `runtimes/v<major>/examples/`. alpha's are this repo's `bindings/wasm/manifold-cad/examples/`. The build fails if a runtime's menu is empty, has an entry without a name or a file, names an example twice or lists a missing file. A first visit opens the newest release's first example, and shows its model, which the build makes, until the first run is done. All of them use the editor's `esbuild.wasm`, and the build fails if one bundles another esbuild version.

The version picker beside the title switches the current script to another runtime in place. Share writes the current runtime into the link, on the site root. A link opens on the runtime it names, and one this editor does not have shows a message instead, without saving or running the script. Links made before versions were named have no `v=` and run on v3, and the console offers the same link with `v=3`. Each saved script remembers its runtime, and scripts saved before that open on v3. A runtime is cached for offline use the first time it loads. Offline, switching to one that never loaded says so and stays on the current one.

## Editor load benchmark

After building the editor with `npm run build:editor` from `bindings/wasm`, run `node benchmark-load.mjs editor-load.json` from this directory. It needs Chrome (`CHROME_BIN`, default `/usr/bin/google-chrome`) and OpenSSL. The default is nine runs per cell. Set `EDITOR_LOAD_REPEATS=1` for a quick run across the full matrix.

The weekly benchmark workflow attaches `editor-load.json` and publishes it with the C++ results on the default branch and on releases.
