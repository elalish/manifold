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

A shareable link carries a model in its hash: `#<name><code><source>`, URI-encoded as a whole. The installed app also handles `web+manifoldcad:<payload>` links, where `<payload>` is the same as that hash, so `web+manifoldcad:Box%3Ccode%3E...` opens the same model as `https://manifoldcad.org/#Box%3Ccode%3E...`. A payload without `<code>` names an existing script or example, such as `web+manifoldcad:Intro`.
