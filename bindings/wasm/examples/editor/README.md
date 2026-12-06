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

A shareable link carries a model in its hash: `#v=<version>&<name><code><source>`, where `<name><code><source>` is URI-encoded as a whole. The installed app also handles `web+manifoldcad:<payload>` links, where `<payload>` is the same as that hash, so `web+manifoldcad:v=4&Box%3Ccode%3E...` opens the same model as `https://manifoldcad.org/#v=4&Box%3Ccode%3E...`. A payload without `<code>` names an existing script or example, such as `web+manifoldcad:Intro`, and never carries `v=`.

## Runtimes

The editor runs each script on a runtime: the worker that bundles and runs it, its `manifold.wasm`, its API types and its examples. `<version>` in a link names the runtime, a major version such as `v=3`, or `v=alpha` for the editor's own build. Released runtimes are copied from npm at build time into `runtime/v<major>/`, see `runtimes` in `vite.config.js` and the examples in `runtimes/v<major>/`. All of them use the editor's `esbuild.wasm`, and the build fails if one bundles another esbuild version.

The version picker next to Run switches the current script to another runtime in place. Share writes the current runtime into the link, on the site root. A link opens on the runtime it names, and one this editor does not have shows a message instead, without saving or running the script. Links made before versions were named have no `v=` and run on v3, with a notice offering the same link with `v=3`. Each saved script remembers its runtime, and scripts saved before that open on v3. A runtime is cached for offline use the first time it loads. Offline, switching to one that never loaded says so and stays on the current one.
