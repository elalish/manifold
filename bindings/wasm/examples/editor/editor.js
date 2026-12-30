// Copyright 2022 The Manifold Authors.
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

// '?url' is vite convention to reference a static asset.
// vite will package the asset and provide a proper URL.
import '@google/model-viewer';
import 'monaco-editor/esm/vs/editor/browser/widget/codeEditor/editor.css';
import 'monaco-editor/esm/vs/editor/standalone/browser/standalone-tokens.css';

import esbuildWasmUrl from 'esbuild-wasm/esbuild.wasm?url';
import manifoldWasmUrl from 'manifold-3d/manifold.wasm?url';
import manifoldWorkerUrl from 'manifold-cad/lib/worker.bundled.js?worker&url';
import {Box3, BufferGeometry, CanvasTexture, CustomBlending, Float32BufferAttribute, Group, LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial, OneFactor, OneMinusDstAlphaFactor, PlaneGeometry, SkinnedMesh} from 'three';

import {collectFiles, decodeWorkspace, encodeWorkspace, freeSuffix, localImports, planImport, standsAlone, WORKSPACE_START} from './workspace.js';

const CODE_START = '<code>';
// Starts a payload that is compressed: zlib, in base64url. No plain payload
// starts with it, as encodeURIComponent escapes '='.
const COMPRESSED_START = 'z=';
const transform = (data, stream) =>
    new Response(new Blob([data]).stream().pipeThrough(stream));
// The current runtime's examples.
let exampleFunctions = new Map();

// Runtimes -------------------------------------------------------------

// A runtime runs scripts: a worker that bundles and evaluates them, its
// manifold.wasm, its API types and its examples. Each released major's is
// copied into runtime/v<major>/ (see vite.config.js), and `alpha` is this
// editor's own build. All of them use this editor's esbuild.wasm.
const releases = Object.keys(__RUNTIMES__);
const runtimes = new Map(releases.map(major => {
  // Absolute, since the worker resolves the wasm URL against its own.
  const base = new URL(`runtime/v${major}/`, window.location.href).href;
  return [
    major, {
      // The package version these files come from.
      release: __RUNTIMES__[major],
      worker: base + 'worker.bundled.js',
      manifoldWasm: base + 'manifold.wasm',
      types: base + 'manifoldCAD.d.ts',
      globals: base + 'manifoldCADGlobals.d.ts',
      // Scripts import the API as manifold-cad/manifoldCAD from 4 on, and as
      // manifold-3d/manifoldCAD in every version.
      packages: Number(major) < 4 ? ['manifold-3d'] :
                                    ['manifold-cad', 'manifold-3d'],
      examples: base + 'examples.json',
    }
  ];
}));
runtimes.set('alpha', {
  worker: manifoldWorkerUrl,
  manifoldWasm: manifoldWasmUrl,
  types: './manifoldCAD.d.ts',
  globals: './manifoldCADGlobals.d.ts',
  packages: ['manifold-cad', 'manifold-3d'],
  examples: './examples.json',
});
// Without a link or a saved script, the newest release.
const defaultVersion = releases.at(-1);
// The oldest release, while a newer one is here too, is the next to retire.
const trailingVersion = releases.length > 1 ? releases[0] : null;
// Links and saved scripts from before runtimes had names ran on v3. Once v3
// is retired, such links are not available here.
const legacyVersion = '3';
const versionLabel = version => version === 'alpha' ? version : `v${version}`;

// Links ---------------------------------------------------------------

// A link's hash is `v=<version>&` followed by a URI-encoded payload: a script
// name, `<name><code><script>` to share a script, or a workspace to share one
// with the scripts it imports. A web+manifoldcad:<hash>
// link arrives as #open=<the link, escaped>. Chrome escapes the whole link
// with uppercase hex, so it starts with this prefix. A hash without a version
// is a payload alone.
const locationHash = window.location.hash.substring(1);
const protocolLink = 'open=web%2Bmanifoldcad%3A';
let sharedPayload = locationHash;
let fragment = '';
let linkVersion = null;
// The workspace the link shares, if any. It is read-only and stays in the link,
// not in storage, so it neither adds to the saved scripts nor sees them.
let sharedWorkspace = null;
try {
  if (locationHash.startsWith(protocolLink)) {
    sharedPayload =
        decodeURIComponent(locationHash.substring(protocolLink.length));
  }
  const versioned = /^v=([^&]*)(?:&(.*))?$/s.exec(sharedPayload);
  if (versioned) {
    linkVersion = versioned[1];
    sharedPayload = versioned[2] ?? '';
  }
  if (sharedPayload.startsWith(COMPRESSED_START)) {
    const base64 = sharedPayload.slice(COMPRESSED_START.length)
                       .replace(/-/g, '+')
                       .replace(/_/g, '/');
    const bytes = Uint8Array.from(atob(base64), char => char.charCodeAt(0));
    fragment =
        await transform(bytes, new DecompressionStream('deflate')).text();
  } else {
    fragment = decodeURIComponent(sharedPayload);
  }
  if (fragment.startsWith(WORKSPACE_START)) {
    sharedWorkspace = decodeWorkspace(fragment);
  }
} catch {
  fragment = '';
}
const isLink = fragment.includes(CODE_START);
const unversionedLink = isLink && linkVersion == null;
// A name without a version is from before versions too, unless it is a saved
// script, which has its own record.
if (unversionedLink ||
    (linkVersion == null && fragment &&
     window.localStorage.getItem('ManifoldCAD' + fragment) == null)) {
  linkVersion = legacyVersion;
}
// Links name the site root, where this editor is.
const siteRoot = new URL('./', window.location.href);

// Resolves when the first run has loaded its files. Files the first model does
// not need wait for it, as they would only slow down the ones it does need.
let endFirstLoad;
const firstLoad = new Promise(resolve => {
  endFirstLoad = resolve;
});
// The ones for editing wait no longer than until the user starts to edit.
let startEditing;
const editing = new Promise(resolve => {
  startEditing = resolve;
});
firstLoad.then(startEditing);

// Resolves when the first run ends so the compiler prefetch waits for it.
let endFirstRun;
const firstRun = new Promise(resolve => {
  endFirstRun = resolve;
});

// The files the runtimes' workers load, which the page has no record of.
const workerFiles = new Set();

const fetched = new Set();
function fetchAgain(name) {
  const {href} = new URL(name, window.location.href);
  if (fetched.has(href) || !href.startsWith(siteRoot.href)) return;
  fetched.add(href);
  fetch(href).catch(() => {});
}

// What a first visit loads before the service worker takes over is not in its
// cache. Fetch it again, now through the service worker. The browser still has
// these files, so they are not downloaded twice.
function cacheLoadedFiles() {
  workerFiles.forEach(fetchAgain);
  new PerformanceObserver(list => {
    for (const {name, workerStart} of list.getEntries()) {
      // A file with a workerStart came through the service worker.
      if (!workerStart) fetchAgain(name);
    }
  }).observe({type: 'resource', buffered: true});
}

if (navigator.serviceWorker) {
  const params = new URLSearchParams(window.location.search);
  const disableServiceWorker = params.has('no-sw');
  const isLocalhost = window.location.hostname === 'localhost' ||
      window.location.hostname === '127.0.0.1';
  const isDevEnv = import.meta.env.DEV;

  if (window.caches) {
    window.caches.keys().then(keys => {
      // Caches are now keyed by deployment scope ('manifoldCAD-cache:'),
      // and the service worker prunes its own. Anything left on the old
      // 'manifoldCAD-cache-' scheme is dead and can go.
      keys.filter(key => key.startsWith('manifoldCAD-cache-'))
          .forEach(key => window.caches.delete(key));
    });
  }

  // Disable the service worker if asked, in development, or on localhost.
  if (disableServiceWorker || isDevEnv || isLocalhost) {
    // Explicit escape hatch for debugging cache-related issues.
    navigator.serviceWorker.getRegistrations().then(registrations => {
      registrations.forEach(registration => registration.unregister());
    });
  } else {
    // Resolve against the current page URL so production asset paths don't
    // redirect registration into /assets.
    const serviceWorkerUrl =
        new URL('./service-worker.js', window.location.href);
    const register = () =>
        navigator.serviceWorker
            .register(serviceWorkerUrl, {scope: './', updateViaCache: 'none'})
            .then(async registration => {
              await navigator.serviceWorker.ready;
              registration.update();
            })
            .catch(error => {
              console.error('Service worker registration failed:', error);
            });
    const cacheCompiler = () => {
      firstRun
          .then(async () => {
            if (!await caches.match(esbuildWasmUrl)) fetchAgain(esbuildWasmUrl);
          })
          .catch(() => {});
    };
    if (navigator.serviceWorker.controller) {
      cacheCompiler();
      register();
    } else {
      // A first visit. Installing the service worker downloads the app shell.
      // Another tab's can take over earlier, while this one is still loading.
      navigator.serviceWorker.addEventListener('controllerchange', () => {
        firstLoad.then(cacheLoadedFiles);
        cacheCompiler();
      }, {once: true});
      firstLoad.then(register);
    }
  }
}

const poster = document.querySelector('#poster');
if (linkVersion != null && !runtimes.has(linkVersion)) {
  // The script stays in the link, unsaved and not run. Nothing else runs, so
  // the editor's controls do nothing.
  const editorLink = document.createElement('a');
  editorLink.href = './';
  editorLink.textContent = 'Open the editor';
  poster.replaceChildren(
      `This link is for ManifoldCAD version "${
          linkVersion}", which is not available here. `,
      editorLink);
  for (const controls of document.querySelectorAll('.header, #editor')) {
    controls.inert = true;
  }
  // The handler below is not set yet: a corrected link, or Back, opens too.
  window.onhashchange = () => window.location.reload();
  await new Promise(() => {});
}

let editor = null;
let monaco = null;
let monacoModulesPromise = null;
let monacoSuggestPromise = null;
let monacoNavigationPromise = null;
let monacoContributionsReady = false;
let autoTypings = null;
let autoTypingsPromise = null;
let updateTypeIndicator = () => {};

function memoizeAsync(loadFn, {resetOnReject = false} = {}) {
  let promise = null;
  return () => {
    if (!promise) {
      promise = Promise.resolve().then(loadFn);
      if (resetOnReject) {
        promise = promise.catch(error => {
          promise = null;
          throw error;
        });
      }
    }
    return promise;
  };
}

const loadMonacoModules = memoizeAsync(async () => {
  monacoModulesPromise =
      Promise
          .all([
            import('monaco-editor/esm/vs/editor/editor.api'),
            // Load TS tokenizer early so first paint has syntax colors
            // without waiting for hover-driven language-service activation.
            import(
                'monaco-editor/esm/vs/basic-languages/typescript/typescript.contribution'),
            import(
                'monaco-editor/esm/vs/language/typescript/monaco.contribution'),
            // '?worker' is vite convention to load a module as a web worker.
            import('monaco-editor/esm/vs/editor/editor.worker?worker'),
            import('monaco-editor/esm/vs/language/typescript/ts.worker?worker'),
          ])
          .then(
              ([monacoModule, _, __, editorWorkerModule, tsWorkerModule]) => ({
                monaco: monacoModule,
                editorWorker: editorWorkerModule.default,
                tsWorker: tsWorkerModule.default,
              }));
  return monacoModulesPromise;
}, {resetOnReject: true});

const ensureMonacoContributionsLoaded = memoizeAsync(
    () => import('monaco-editor/esm/vs/editor/editor.all').then(module => {
      monacoContributionsReady = true;
      return module;
    }),
    {resetOnReject: true});

function ensureMonacoSuggestLoaded() {
  // Load only the minimal contributions needed for autocomplete/parameter
  // hints. These need to be loaded before editor creation to attach reliably.
  monacoSuggestPromise =
      monacoSuggestPromise ?? ensureMonacoSuggestLoadedMemoized();
  return monacoSuggestPromise;
}

const ensureMonacoSuggestLoadedMemoized = memoizeAsync(
    () => Promise.all([
      import(
          'monaco-editor/esm/vs/editor/contrib/suggest/browser/suggestController.js'),
      import(
          'monaco-editor/esm/vs/editor/contrib/parameterHints/browser/parameterHints.js'),
    ]),
    {resetOnReject: true});

const ensureMonacoEditingLoaded = memoizeAsync(
    () => Promise.all([
      import(
          'monaco-editor/esm/vs/editor/contrib/bracketMatching/browser/bracketMatching.js'),
      import(
          'monaco-editor/esm/vs/editor/contrib/find/browser/findController.js'),
      import(
          'monaco-editor/esm/vs/editor/contrib/wordHighlighter/browser/wordHighlighter.js'),
    ]),
    {resetOnReject: true});

function ensureMonacoNavigationLoaded() {
  // Minimal contributions that enable clickable links + hover + "go to
  // definition" without pulling the full `editor.all` bundle up-front.
  monacoNavigationPromise =
      monacoNavigationPromise ?? ensureMonacoNavigationLoadedMemoized();
  return monacoNavigationPromise;
}

const ensureMonacoNavigationLoadedMemoized = memoizeAsync(
    () => Promise.all([
      import('monaco-editor/esm/vs/editor/contrib/links/browser/links.js'),
      import(
          'monaco-editor/esm/vs/editor/contrib/hover/browser/hoverContribution.js'),
      import(
          'monaco-editor/esm/vs/editor/contrib/gotoSymbol/browser/goToCommands.js'),
    ]),
    {resetOnReject: true});

// Pane resizing - draggable pane dividers ---------------------

const LEFT_PANE_MIN_PERCENT = 20;
const LEFT_PANE_MAX_PERCENT = 80;
const VIEWER_PANE_MIN_PERCENT = 35;
const VIEWER_PANE_MAX_PERCENT = 90;

// Keep percentages within practical bounds so panes stay usable.
function clampToRange(value, minValue, maxValue) {
  return Math.min(maxValue, Math.max(minValue, value));
}

// Attach pointer-drag behavior to a splitter element.
// The callback receives pointer-move events and applies the layout update.
function attachSplitterDrag(splitterElement, handleDragMove) {
  if (!splitterElement) return;

  splitterElement.addEventListener('pointerdown', pointerDownEvent => {
    const isMobileLayout = window.matchMedia('(max-width: 820px)').matches;
    if (isMobileLayout || pointerDownEvent.button !== 0) return;

    pointerDownEvent.preventDefault();
    splitterElement.focus({preventScroll: true});
    splitterElement.setPointerCapture(pointerDownEvent.pointerId);

    const dragAbortController = new AbortController();
    const onPointerMove = moveEvent => handleDragMove(moveEvent);
    const onPointerEnd = endEvent => {
      splitterElement.releasePointerCapture(endEvent.pointerId);
      dragAbortController.abort();
    };

    splitterElement.addEventListener('pointermove', onPointerMove, {
      signal: dragAbortController.signal,
    });
    splitterElement.addEventListener('pointerup', onPointerEnd, {
      signal: dragAbortController.signal,
    });
    splitterElement.addEventListener('pointercancel', onPointerEnd, {
      signal: dragAbortController.signal,
    });
  });
}

function setupPaneSplitters() {
  const pageElement = document.querySelector('.page');
  const workbenchElement = document.getElementById('workbench');
  const rightPaneElement = document.getElementById('rightPane');
  const horizontalSplitterElement = document.getElementById('split-x');
  const verticalSplitterElement = document.getElementById('split-y');
  if (!pageElement || !workbenchElement || !rightPaneElement) return;

  function setup(splitter, container, property, key, min, max) {
    if (!splitter) return;
    const across = splitter.getAttribute('aria-orientation') === 'vertical';
    const decrease = across ? 'ArrowLeft' : 'ArrowUp';
    const increase = across ? 'ArrowRight' : 'ArrowDown';
    const defaultSize =
        parseFloat(getComputedStyle(pageElement).getPropertyValue(property));
    let size;
    splitter.setAttribute('aria-valuemin', min);
    splitter.setAttribute('aria-valuemax', max);

    function resize(percent, save = true) {
      size = clampToRange(percent, min, max);
      pageElement.style.setProperty(property, `${size}%`);
      splitter.setAttribute('aria-valuenow', Math.round(size));
      if (save) localStorage.setItem(key, size);
    }

    function reset() {
      resize(defaultSize, false);
      localStorage.removeItem(key);
    }

    const saved = parseFloat(localStorage.getItem(key));
    resize(Number.isFinite(saved) ? saved : defaultSize, false);
    attachSplitterDrag(splitter, event => {
      const bounds = container.getBoundingClientRect();
      const fraction = across ? (event.clientX - bounds.left) / bounds.width :
                                (event.clientY - bounds.top) / bounds.height;
      resize(fraction * 100);
    });
    splitter.addEventListener('dblclick', reset);
    splitter.addEventListener('keydown', event => {
      if (event.key === 'Enter') {
        reset();
      } else if (event.key === decrease || event.key === increase) {
        resize(size + (event.key === decrease ? -2 : 2));
      } else {
        return;
      }
      event.preventDefault();
    });
  }

  setup(
      horizontalSplitterElement, workbenchElement, '--left-pane',
      'leftPanePercent', LEFT_PANE_MIN_PERCENT, LEFT_PANE_MAX_PERCENT);
  setup(
      verticalSplitterElement, rightPaneElement, '--viewer-pane',
      'viewerPanePercent', VIEWER_PANE_MIN_PERCENT, VIEWER_PANE_MAX_PERCENT);
}

setupPaneSplitters();

// Edit UI ------------------------------------------------------------

const undoButton = document.querySelector('#undo');
const redoButton = document.querySelector('#redo');
const formatButton = document.querySelector('#format');
const shareButton = document.querySelector('#share');

undoButton.onclick = () => editor.trigger('ignored', 'undo');
redoButton.onclick = () => editor.trigger('ignored', 'redo');
formatButton.onclick = () =>
    editor.trigger('ignored', 'editor.action.formatDocument');

async function compress(payload) {
  const compressed = transform(payload, new CompressionStream('deflate'));
  let binary = '';
  for (const byte of new Uint8Array(await compressed.arrayBuffer())) {
    binary += String.fromCharCode(byte);
  }
  return COMPRESSED_START +
      btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

const tokens = code => monaco.editor.tokenize(code, 'typescript');

// What a link to the open script carries: the script, with those it imports. A
// script that imports any is a workspace even if they are not found, or it
// would use the scripts of whoever opens the link.
function sharedText(name) {
  const entry = sharedFiles.get(name) ?? name;
  const source = editor.getValue();
  if (standsAlone(source, tokens(source))) return entry + CODE_START + source;
  const files = collectFiles(
      entry, source, recordedRuntime(name), importableScripts(),
      code => localImports(code, tokens(code)));
  return encodeWorkspace({entry, files});
}

let shareCount = 0;
shareButton.onclick = async () => {
  if (!editor || !runtimeVersion) return;
  const share = ++shareCount;
  const name = currentFileElement.textContent;
  const payload = sharedText(name);
  const plain = encodeURIComponent(payload);
  const url = new URL(siteRoot);
  const version = recordedRuntime(name);
  const copy = encoded => {
    url.hash = `#v=${version}&${encoded}`;
    return navigator.clipboard.writeText(url.toString());
  };
  const copied = copy(plain);
  console.log('Shareable link copied to clipboard!');
  console.log('Consider shortening this URL using tinyURL.com');
  try {
    const packed = await compress(payload);
    await copied;
    // A later Share may already have copied its link.
    if (share === shareCount && packed.length < plain.length) {
      await copy(packed);
    }
  } catch {
    // The plain link stays copied in a browser that only copies during the
    // click, like older Safari.
  }
};

// The version picker shows the current runtime, with alpha as the Greek
// letter, and switches the current script to another. Picking the current one
// cancels a switch still loading, and picking the one loading waits for it.
const versionPicker = document.querySelector('#version');
const versionDropdown = document.querySelector('#versionDropdown');
const docsLink = document.querySelector('#docs');
const pickerLabel = version =>
    version === 'alpha' ? '\u03b1' : versionLabel(version);
const versionButtons = new Map();
for (const version of runtimes.keys()) {
  const item = document.createElement('button');
  item.type = 'button';
  item.classList.add('blue', 'version-item');
  if (version === 'alpha') {
    item.classList.add('alpha');
  }
  item.textContent = pickerLabel(version);
  item.dataset.version = version;
  item.onclick = () => {
    if (version !== requestedVersion) {
      setRuntime(version);
    }
  };
  versionButtons.set(version, item);
  versionDropdown.appendChild(item);
}

// The console's first line names the current runtime's version.
const buildInfo = document.querySelector('#build-info');
// Under it, notes about the current runtime and script.
const consoleNotes = document.querySelector('#console-notes');
// The script a link without a version opened, on the legacy version.
let unversionedScript = null;
function showConsoleNotes() {
  const notes = [];
  if (runtimeVersion === trailingVersion) {
    const trailing = versionLabel(trailingVersion);
    const newest = versionLabel(defaultVersion);
    notes.push(
        `ManifoldCAD ${trailing} will be retired in a future version. ` +
        `Move scripts on it to ${newest}.\n`);
  }
  const name = currentFileElement.textContent;
  if (name === unversionedScript && runtimeVersion === legacyVersion &&
      recordedRuntime(name) === legacyVersion) {
    const link = document.createElement('span');
    link.classList.add('link');
    link.textContent =
        new URL(`#v=${legacyVersion}&${sharedPayload}`, siteRoot).href;
    const legacy = versionLabel(legacyVersion);
    notes.push(
        'This link does not say which ManifoldCAD version it was made for, ' +
            `so it runs on ${legacy}. Save this link instead, which does:\n`,
        link, '\n');
  }
  consoleNotes.replaceChildren(...notes);
}

// File UI ------------------------------------------------------------
const fileButton = document.querySelector('#file');
const importButton = document.querySelector('#import');
const currentFileElement = document.querySelector('#current');
const currentEditElement = document.querySelector('#current-edit');
const fileDropdown = document.querySelector('#fileDropdown');
const saveContainer = document.querySelector('#save');
const saveDropdown = document.querySelector('#saveDropdown');
const saveArrow = document.querySelector('#save .uparrow');

const hideDropdown = function() {
  fileDropdown.classList.remove('show');
  saveDropdown.classList.remove('show');
  versionDropdown.classList.remove('show');
  saveArrow.classList.remove('down');
  versionPicker.setAttribute('aria-expanded', 'false');
};
const toggleFileDropdown = function(event) {
  // A space typed while renaming can also activate the enclosing button.
  if (currentFileElement.isContentEditable) return;
  event.stopPropagation();
  fileDropdown.classList.toggle('show');
};
const toggleSaveDropdown = function(event) {
  event.stopPropagation();
  saveDropdown.classList.toggle('show');
  saveArrow.classList.toggle('down');
};
fileButton.onclick = toggleFileDropdown;
saveArrow.parentElement.onclick = toggleSaveDropdown;
versionPicker.onclick = event => {
  event.stopPropagation();
  const shown = versionDropdown.classList.toggle('show');
  versionPicker.setAttribute('aria-expanded', String(shown));
};
document.body.onclick = hideDropdown;

const prefix = 'ManifoldCAD';
function getScript(name) {
  return window.localStorage.getItem(prefix + name);
}
function setScript(name, code) {
  window.localStorage.setItem(prefix + name, code);
}
function removeScript(name) {
  window.localStorage.removeItem(prefix + name);
}

// The names the list shows the shared workspace's files by, each with its name
// in the workspace. The entry comes first.
const sharedFiles = new Map();

// The workspace of the open script, as {entry, version, files}, or null if the
// script is not from one.
function getSharedWorkspace() {
  if (!sharedFiles.has(currentFileElement.textContent)) return null;
  const {entry, version, files} = sharedWorkspace;
  return {entry, version, files: {...files}};
}

// The source of a script that can't be edited, else undefined.
function readOnlySource(name) {
  return sharedFiles.has(name) ? sharedWorkspace.files[sharedFiles.get(name)] :
                                 exampleFunctions.get(name);
}

// The runtime each saved script runs on, one key per script so tabs do not
// overwrite each other's. Scripts saved before runtimes had names have none,
// and run on the legacy version.
const runtimePrefix = 'manifoldcad-runtime:';
function scriptRuntime(name) {
  if (sharedFiles.has(name)) return sharedWorkspace.version;
  return window.localStorage.getItem(runtimePrefix + name) ?? legacyVersion;
}
function setScriptRuntime(name, version) {
  if (sharedFiles.has(name)) {
    sharedWorkspace.version = version;
    return;
  }
  try {
    if (version == null) {
      window.localStorage.removeItem(runtimePrefix + name);
    } else {
      window.localStorage.setItem(runtimePrefix + name, version);
    }
  } catch {
    // With storage full the script opens on the legacy version next time.
  }
}
// A saved script opened when its runtime could not load. It runs on another
// for now, and keeps the record of its own.
let heldScript = null;
function recordedRuntime(name) {
  if (sharedFiles.has(name)) return sharedWorkspace.version;
  return heldScript?.name === name ? heldScript.version : runtimeVersion;
}
// The address of a script, so a reload opens it on the same runtime.
function linkHash(name) {
  const payload =
      sharedFiles.has(name) ? sharedPayload : encodeURIComponent(name);
  return `#v=${recordedRuntime(name)}&${payload}`;
}
function nthKey(n) {
  if (n >= window.localStorage.length) return;
  const key = window.localStorage.key(n);
  if (key.startsWith(prefix)) {
    return key.slice(prefix.length);
  }
}

function getAllScripts() {
  const files = Object.create(null);
  for (const [name, contents] of exampleFunctions) {
    files[name] = contents;
  }

  for (let i = 0; i < window.localStorage.length; i++) {
    const key = nthKey(i);
    if (!key || key === 'currentName' || key === 'safe') continue;
    files[key] = getScript(key)
  }
  return files;
}

// The scripts the open one can import: a workspace's own, or all others.
function importableScripts() {
  return getSharedWorkspace()?.files ?? getAllScripts();
}

function getModelForScript(filename) {
  if (!monaco) {
    throw new Error('Monaco is not initialized yet.');
  }
  // A workspace has its own folder, so its scripts find each other's types.
  const path = sharedFiles.has(filename) ?
      `${sharedFiles.keys().next().value}/${sharedFiles.get(filename)}` :
      filename;
  const uri = monaco.Uri.parse(`inmemory://model/${path}.ts`);
  const model = monaco.editor.getModel(uri) ||
      monaco.editor.createModel('', 'typescript', uri);
  model.updateOptions({tabSize: 2});
  return model;
}

// Whether this tab has edits to the current script that it has not saved.
// Another tab may have saved the same script since, so a tab only writes the
// code it changed.
let unsavedEdits = false;

function saveCurrent() {
  if (editor && runtimeVersion) {
    const currentName = currentFileElement.textContent;
    if (readOnlySource(currentName) == null) {
      if (unsavedEdits) {
        // The code was written on this runtime, so the two are saved together.
        setScript(currentName, editor.getValue());
        unsavedEdits = false;
        setScriptRuntime(currentName, recordedRuntime(currentName));
      } else if (
          getScript(currentName) != null &&
          window.localStorage.getItem(runtimePrefix + currentName) == null) {
        // A script saved before runtimes were recorded keeps the one it opened
        // on. An existing record stays, as another tab may have changed it.
        setScriptRuntime(currentName, recordedRuntime(currentName));
      }
    }
  }
};

window.onpagehide = saveCurrent;
window.beforeunload = saveCurrent;
// The editor's own changes to the address do not fire this, so it was a link
// pasted into this tab, or Back or Forward. The page reads its link as it
// loads. If the save fails, the page stays and keeps the edits.
window.onhashchange = () => {
  saveCurrent();
  window.location.reload();
};

let switchingModel = null;
let isExample = true;
function syncCurrentEditVisibility(scriptName) {
  if (!currentEditElement) return;
  // Show current edit icon only for user scripts.
  currentEditElement.style.display =
      readOnlySource(scriptName) == null ? 'inline-block' : 'none';
}

let resetCamera = true;

// Trigger auto-typings resolution without changing the script
// text or adding an undo history entry.
function touchModel(model) {
  for (let line = 1; line <= model.getLineCount(); line++) {
    if (model.getLineLength(line) > 0) {
      const range = new monaco.Range(line, 1, line, 2);
      model.applyEdits([{range, text: model.getValueInRange(range)}]);
      return;
    }
  }
}

function switchTo(scriptName) {
  if (editor) {
    currentFileElement.textContent = scriptName;
    try {
      // Only its link opens a workspace again.
      if (!sharedFiles.has(scriptName)) setScript('currentName', scriptName);
    } catch {
      // With storage full the next visit opens the last name it could save.
    }
    const readOnly = readOnlySource(scriptName);
    isExample = readOnly != null;
    importButton.classList.toggle('hide', !sharedFiles.has(scriptName));
    syncCurrentEditVisibility(scriptName);
    showConsoleNotes();
    const code = readOnly ?? getScript(scriptName) ?? '';
    const hash = linkHash(scriptName);
    if (window.location.hash !== hash) history.pushState(null, '', hash);
    const model = getModelForScript(scriptName);
    switchingModel = model;
    try {
      editor.setModel(model);
      resetCamera = true;
      // Another script's model is not this one's to show or save.
      if (output.name !== scriptName) {
        clearOutput();
        mv.showPoster?.();
        poster.textContent = 'Run to see this model';
      }

      // Only call model.setValue() when the code actually changes.
      // This avoids unnecessary UI resets while still triggering
      // onDidChangeModelContent so monaco-editor-auto-typings updates types.
      if (model.getValue() !== code) {
        model.setValue(code);
      } else {
        touchModel(model);
      }

      unsavedEdits = false;
    } finally {
      switchingModel = null;
    }
    editor.setScrollTop(0);
    runButton.disabled = false;
  }
}

function createDropdownItem(name) {
  const container = document.createElement('div');
  container.classList.add('item');
  const button = document.createElement('button');
  container.appendChild(button);
  button.type = 'button';
  button.classList.add('blue', 'item');
  const label = document.createElement('span');
  button.appendChild(label);
  label.textContent = name;

  button.onclick = function() {
    if (!runtimeVersion) return;
    saveCurrent();
    // A saved script opens on its own runtime.
    const name = label.textContent;
    const version =
        exampleFunctions.has(name) ? runtimeVersion : scriptRuntime(name);
    if (version !== runtimeVersion && runtimes.has(version)) {
      setRuntime(version, name);
    } else {
      cancelRuntimeSwitch();
      switchTo(name);
    }
  };
  // Stop text input spaces from triggering the button
  button.onkeyup = function(event) {
    event.preventDefault();
  };
  return button;
}

function addIcon(button) {
  const icon = document.createElement('button');
  icon.classList.add('icon');
  button.parentElement.appendChild(icon);
  return icon;
}

function nameTaken(name) {
  // 'safe' and 'currentName' share the script storage prefix.
  if (name === 'safe' || name === 'currentName' || getScript(name) != null ||
      readOnlySource(name) != null)
    return true;
  // The read-only entry's Monaco model also occupies <root>/<entry>.
  const root = sharedFiles.keys().next().value;
  return root != null && name === `${root}/${sharedWorkspace.entry}`;
}

function uniqueName(name) {
  return name + freeSuffix(suffix => nameTaken(name + suffix));
}

function addEdit(button) {
  const label = button.firstChild;
  const trash = addIcon(button);
  trash.classList.add('trash');
  trash.setAttribute('aria-label', 'Delete script');
  let lastClick = 0;

  trash.onclick = function(event) {
    event.stopPropagation();
    if (button.classList.contains('blue')) {
      lastClick = performance.now();
      button.classList.remove('blue');
      button.classList.add('red');
      document.body.addEventListener('click', function() {
        button.classList.add('blue');
        button.classList.remove('red');
      }, {once: true});
    } else if (performance.now() - lastClick > 500) {
      removeScript(label.textContent);
      setScriptRuntime(label.textContent, null);
      if (heldScript?.name === label.textContent) heldScript = null;
      if (runName === label.textContent) runName = null;
      if (unversionedScript === label.textContent) unversionedScript = null;
      if (currentFileElement.textContent == label.textContent) {
        switchTo(exampleFunctions.keys().next().value);
      }
      const container = button.parentElement;
      container.parentElement.removeChild(container);
    }
  };
}

function startRenameCurrentScript() {
  const oldName = currentFileElement.textContent;
  if (readOnlySource(oldName) != null) return;

  hideDropdown();
  const code = getScript(oldName) ?? '';
  currentEditElement.style.display = 'none';
  // Rename in the same place (no extra input box).
  currentFileElement.contentEditable = 'true';
  currentFileElement.classList.add('renaming');
  currentFileElement.spellcheck = false;
  currentFileElement.focus();
  const selection = window.getSelection();
  const range = document.createRange();
  range.selectNodeContents(currentFileElement);
  selection.removeAllRanges();
  selection.addRange(range);

  function finishRename(revert = false) {
    // Ending the edit below blurs the label, which would finish the rename a
    // second time, even after Escape.
    currentFileElement.onblur = null;
    const input = currentFileElement.textContent.trim();
    const shouldRename = !revert && input && input !== oldName;
    const newName = shouldRename ? uniqueName(input) : oldName;
    currentFileElement.contentEditable = 'false';
    currentFileElement.classList.remove('renaming');
    currentFileElement.textContent = newName;
    if (shouldRename) {
      // Keep storage key and dropdown label in sync with new name.
      setScript('currentName', newName);
      removeScript(oldName);
      setScript(newName, code);
      // Another tab may have changed the saved runtime, so keep that one.
      setScriptRuntime(
          newName,
          window.localStorage.getItem(runtimePrefix + oldName) ??
              recordedRuntime(oldName));
      setScriptRuntime(oldName, null);
      if (heldScript?.name === oldName) heldScript.name = newName;
      if (output.name === oldName) output.name = newName;
      if (runName === oldName) runName = newName;
      if (unversionedScript === oldName) unversionedScript = newName;
      history.replaceState(null, '', linkHash(newName));
      for (const item of fileDropdown.children) {
        const span = item.querySelector('button span');
        if (span && span.textContent === oldName) {
          span.textContent = newName;
          break;
        }
      }
    }
    syncCurrentEditVisibility(currentFileElement.textContent);
  }

  currentFileElement.onkeydown = event => {
    // Enter = save, Escape = cancel.
    if (event.key === 'Enter') {
      event.preventDefault();
      finishRename();
    } else if (event.key === 'Escape') {
      event.preventDefault();
      finishRename(true);
    }
  };
  currentFileElement.onblur = () => finishRename();
}

if (currentEditElement) {
  currentEditElement.onclick = event => {
    event.preventDefault();
    event.stopPropagation();
    startRenameCurrentScript();
  };
}

const newButton = document.querySelector('#new');
function listScript(name) {
  const button = createDropdownItem(name);
  newButton.insertAdjacentElement('afterend', button.parentElement);
  addEdit(button);
  return button;
}

function newItem(code, scriptName = undefined) {
  const name = uniqueName(scriptName || 'New Script');
  setScript(name, code);
  setScriptRuntime(name, runtimeVersion);
  return {button: listScript(name), name};
};

// List the shared workspace's files, by names no script has: the entry's, and
// `<entry>/<file>` for the others. Returns the entry's.
function listWorkspace() {
  const {entry, files} = sharedWorkspace;
  const others = Object.keys(files).filter(file => file !== entry);
  // Not even the entry's `<entry>/<entry>` is taken, as its model has it.
  const root =
      entry + freeSuffix(suffix => {
        const name = entry + suffix;
        return nameTaken(name) ||
            Object.keys(files).some(file => nameTaken(`${name}/${file}`));
      });
  sharedFiles.set(root, entry);
  for (const file of others) sharedFiles.set(`${root}/${file}`, file);
  for (const name of [...sharedFiles.keys()].reverse()) {
    const button = createDropdownItem(name);
    button.title = 'Shared, read-only. Editing it makes a copy.';
    newButton.insertAdjacentElement('afterend', button.parentElement);
    getModelForScript(name).setValue(readOnlySource(name));
  }
  return root;
}

importButton.onclick = () => {
  const workspace = getSharedWorkspace();
  if (!workspace) return;

  // Save the whole workspace before adding anything to the menu. If storage
  // fills up, remove only the new files, leaving the shared link open.
  let plan;
  const saved = [];
  try {
    plan = planImport(workspace, getAllScripts(), tokens, nameTaken);
    for (const [name, code] of plan.copies) {
      setScript(name, code);
      saved.push(name);
      window.localStorage.setItem(runtimePrefix + name, workspace.version);
    }
  } catch (error) {
    for (const name of saved) {
      removeScript(name);
      setScriptRuntime(name, null);
    }
    console.log(`Could not import workspace: ${error.message}`);
    return;
  }

  for (const [name, code] of plan.copies) {
    if (name === plan.entry) continue;
    listScript(name);
    getModelForScript(name).setValue(code);
  }
  listScript(plan.entry).click();
};

newButton.onclick = function() {
  if (!runtimeVersion) return;
  newItem('').button.click();
};

const runButton = document.querySelector('#compile');
let autoExecute = true;

function initializeRun(run = autoExecute) {
  runButton.disabled = false;
  if (run) {
    runButton.click();
  } else {
    poster.textContent = 'Auto-run disabled';
    endFirstLoad();
  }
}

// Runtime switching ----------------------------------------------------

const lastRuntimeKey = 'manifoldcad-last-runtime';
let runtimeVersion = null;
// Resolves to the current runtime's worker once it is ready.
let manifoldWorker = null;
let typeLibs = [];
let runtimeRequest = 0;
// The runtime the latest switch is loading, if any.
let requestedVersion = null;

// Load a runtime's examples and types and start its worker. Rejects if any of
// it fails to load, such as offline when the runtime was never used.
async function loadRuntime(version) {
  const runtime = runtimes.get(version);
  const text = url => fetch(url).then(response => {
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    return response.text();
  });
  const worker = startWorker(runtime);
  try {
    const [menu, types, globals] = await Promise.all([
      text(runtime.examples), text(runtime.types), text(runtime.globals), worker
    ]);
    const examples =
        new Map(JSON.parse(menu).map(({name, source}) => [name, source]));
    return {version, examples, types, globals, worker};
  } catch (error) {
    worker.then(started => started.terminate(), () => {});
    throw error;
  }
}

// Load a runtime, or give up after `ms` and stop it if it loads late.
function loadRuntimeWithin(version, ms = 60000) {
  const loading = loadRuntime(version);
  let timer;
  const deadline = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error('timed out')), ms);
  });
  return Promise.race([loading, deadline])
      .catch(error => {
        loading.then(
            late => late.worker.then(worker => worker.terminate()), () => {});
        throw error;
      })
      .finally(() => clearTimeout(timer));
}

// Make a loaded runtime the current one, and remember it as the last runtime
// used unless told not to.
function useRuntime(
    {version, examples, types, globals, worker}, remember = true) {
  manifoldWorker?.then(old => old.terminate(), () => {});
  manifoldWorker = worker;
  if (runButton.classList.contains('cancel')) finishRun();
  // The old worker made these, and they went with it.
  threeMFRequest = null;
  clearOutput();
  // At startup there is no old model to hide.
  if (runtimeVersion) mv.showPoster();
  heldScript = null;
  runtimeVersion = version;
  try {
    if (remember) window.localStorage.setItem(lastRuntimeKey, version);
  } catch {
    // Full storage only means the next visit may start elsewhere.
  }
  document.querySelector('#version-current').textContent = pickerLabel(version);
  versionPicker.setAttribute(
      'aria-label', `ManifoldCAD version ${versionLabel(version)}`);
  if (version === 'alpha') {
    versionPicker.classList.add('alpha');
  } else {
    versionPicker.classList.remove('alpha');
  }
  for (const [v, button] of versionButtons) {
    if (v === version) {
      button.style.display = 'none';
    } else {
      button.style.display = '';
    }
  }
  docsLink.href = `./docs/${versionLabel(version)}/jsuser/`;
  // A release names its version. The editor's own runtime also names the
  // commit it was built from, and links to it.
  const {release} = runtimes.get(version);
  const commit = __MANIFOLD_COMMIT__.substring(0, 7);
  buildInfo.textContent = `ManifoldCAD ${release ?? __MANIFOLD_VERSION__}`;
  buildInfo.removeAttribute('href');
  if (!release && commit) {
    buildInfo.textContent += ` (${commit})`;
    buildInfo.href =
        `https://github.com/elalish/manifold/commit/${__MANIFOLD_COMMIT__}`;
  }
  showConsoleNotes();

  const defaults = monaco.languages.typescript.typescriptDefaults;
  for (const lib of typeLibs) lib.dispose();
  typeLibs = runtimes.get(version).packages.map(
      packageName => defaults.addExtraLib(
          types,
          `inmemory://model/node_modules/${packageName}/manifoldCAD.d.ts`));
  // Types in the global namespace for top-level scripts.
  // This could be improved in the future.  API-Extractor intentionally doesn't
  // global variables, so another tool may be a better fit.
  typeLibs.push(defaults.addExtraLib(
      globals.replace(/^export /gm, ''),
      'inmemory://model/manifoldCADGlobals.d.ts'));

  // The examples follow the saved scripts in the file list. A saved script
  // keeps its name, so an example with the same name is left out.
  const oldExamples = exampleFunctions;
  exampleFunctions = new Map([...examples].filter(
      ([name]) => getScript(name) == null && !sharedFiles.has(name)));
  for (const item of fileDropdown.querySelectorAll('.example')) item.remove();
  for (const [name, code] of exampleFunctions) {
    const button = createDropdownItem(name);
    button.parentElement.classList.add('example');
    fileDropdown.appendChild(button.parentElement);
    getModelForScript(name).setValue(code);
  }
  for (const name of oldExamples.keys()) {
    if (!exampleFunctions.has(name) && getScript(name) == null) {
      monaco.editor.getModel(monaco.Uri.parse(`inmemory://model/${name}.ts`))
          ?.dispose();
    }
  }
}

// Switch to another runtime and open `name` there, or else its first example.
// With no name, the script open when it loads goes along. Only the latest
// request counts. If the runtime cannot load within a minute, nothing changes.
async function setRuntime(version, name = null) {
  const request = ++runtimeRequest;
  requestedVersion = version;
  let loaded;
  try {
    loaded = await loadRuntimeWithin(version);
  } catch (error) {
    if (request === runtimeRequest) {
      requestedVersion = null;
      if (name != null && name !== currentFileElement.textContent &&
          (getScript(name) != null || sharedFiles.has(name))) {
        // A saved or shared script opens anyway, on this runtime for now and
        // without running, and keeps its own.
        saveCurrent();
        heldScript = {name, version};
        switchTo(name);
        console.log(`Could not load the ${versionLabel(version)} runtime, so ${
            name} opens on ${versionLabel(runtimeVersion)} for now: ${
            error.message}`);
      } else {
        console.log(`Could not load the ${
            versionLabel(version)} runtime, so this stays on ${
            versionLabel(runtimeVersion)}: ${error.message}`);
      }
    }
    return;
  }
  if (request !== runtimeRequest) {
    loaded.worker.then(worker => worker.terminate());
    return;
  }
  requestedVersion = null;
  // A rename in progress finishes first.
  if (currentFileElement.isContentEditable) currentFileElement.onblur();
  const pickedRuntime = name == null;
  name ??= currentFileElement.textContent;
  try {
    saveCurrent();
  } catch (error) {
    loaded.worker.then(worker => worker.terminate());
    console.log(
        `Could not save ${currentFileElement.textContent}, so this stays on ${
            versionLabel(runtimeVersion)}: ${error.message}`);
    return;
  }
  useRuntime(loaded);
  // A runtime picked for a saved script is its runtime from now on. So is one
  // picked for a workspace.
  if (pickedRuntime && (getScript(name) != null || sharedFiles.has(name))) {
    setScriptRuntime(name, version);
  }
  switchTo(
      readOnlySource(name) != null || getScript(name) != null ?
          name :
          exampleFunctions.keys().next().value);
  initializeRun();
}

function cancelRuntimeSwitch() {
  ++runtimeRequest;
  requestedVersion = null;
}

// Editor ------------------------------------------------------------

async function createEditor() {
  // A link to a script runs it on the version it names. Otherwise a saved
  // script with a record runs on its own runtime, and anything else on the
  // version a bare link names, else a saved script on the legacy version and
  // the rest on the last one used.
  const startName = fragment || getScript('currentName');
  const saved = getScript(startName) != null && startName !== 'safe' &&
      startName !== 'currentName';
  const recorded =
      saved && window.localStorage.getItem(runtimePrefix + startName) != null;
  const lastVersion = window.localStorage.getItem(lastRuntimeKey);
  let version = (fragment || !recorded ? linkVersion : null) ??
      (saved ? scriptRuntime(startName) : lastVersion);
  if (!runtimes.has(version)) version = defaultVersion;
  // A first visit loads the editor alongside, so it gets longer.
  const loading = loadRuntimeWithin(version, 180000);
  // Handled below, after Monaco has loaded.
  loading.catch(() => {});

  const monacoModules = await loadMonacoModules();
  monaco = monacoModules.monaco;
  const {editorWorker, tsWorker} = monacoModules;
  await Promise.all([
    ensureMonacoSuggestLoaded(),
    ensureMonacoNavigationLoaded(),
    ensureMonacoEditingLoaded(),
  ]);
  self.MonacoEnvironment = {
    getWorker: async (_, label) => {
      if (label === 'typescript' || label === 'javascript') {
        await editing;
        return new tsWorker();
      } else {
        return new editorWorker();
      }
    }
  };

  // Keep Monaco's built-in light syntax and selection colours.
  monaco.editor.defineTheme('manifold-light', {
    base: 'vs',
    inherit: true,
    rules: [],
    colors: {
      'editor.lineHighlightBackground': '#F7F4F9',
      'editor.lineHighlightBorder': '#00000000',
      'editorLineNumber.activeForeground': '#57386D',
      'scrollbarSlider.background': '#62497559',
      'scrollbarSlider.hoverBackground': '#624975A6',
      'scrollbarSlider.activeBackground': '#624975D9',
    },
  });
  monaco.editor.defineTheme('manifold-dark', {
    base: 'vs-dark',
    inherit: true,
    rules: [
      {token: 'comment', foreground: '9DCD90'},
      {token: 'keyword', foreground: '99BAFF'},
      {token: 'type.identifier', foreground: '7ADEE2'},
      {token: 'string', foreground: 'FFACAC'},
      {token: 'number', foreground: '86D5B4'},
    ],
    colors: {
      'editor.background': '#1C1C1C',
      'editor.foreground': '#F6F6F6',
      'editorLineNumber.foreground': '#B9B9B9',
      'editor.lineHighlightBackground': '#28232C',
      'editor.lineHighlightBorder': '#00000000',
      'editorLineNumber.activeForeground': '#E1C8F1',
      'scrollbarSlider.background': '#C4ADCF59',
      'scrollbarSlider.hoverBackground': '#C4ADCFA6',
      'scrollbarSlider.activeBackground': '#C4ADCFD9',
      'editor.selectionBackground': '#304463',
      'editor.inactiveSelectionBackground': '#333D4D',
      'editorBracketHighlight.foreground1': '#99BAFF',
      'editorBracketHighlight.foreground2': '#A3D689',
      'editorBracketHighlight.foreground3': '#BDADFF',
    },
  });

  editor = monaco.editor.create(document.getElementById('editor'), {
    language: 'typescript',
    theme: editorTheme(),
    renderLineHighlight: 'all',
    renderLineHighlightOnlyWhenFocus: true,
    automaticLayout: true,
    minimap: {enabled: false},
    quickSuggestions: true,
    suggestOnTriggerCharacters: true,
    parameterHints: {enabled: true},


    // make monaco editor to wrap the content,and hide horizontal
    // scrollbar----start----:

    // make text wrap to the next line when it exceeds the width of the editor:
    wordWrap: 'on',

    // remove horizontal scrollbar:
    scrollbar: {
      horizontal: 'hidden',
      verticalScrollbarSize: 8,
    },
    // make monaco editor to wrap the content,and hide horizontal
    // scrollbar----end-------.


  });

  monaco.languages.typescript.typescriptDefaults.setCompilerOptions({
    target: monaco.languages.typescript.ScriptTarget.ESNext,
    // Scripts are ES modules: they can use import.meta and top-level await.
    module: monaco.languages.typescript.ModuleKind.ESNext,
    allowNonTsExtensions: true,
  });
  // Scripts import each other, so the type checker needs every script, not
  // just the one it is checking. Otherwise an import of a script it has not
  // seen yet, like a helper listed after the script that uses it, is flagged
  // as missing.
  monaco.languages.typescript.typescriptDefaults.setEagerModelSync(true);

  // Share finds a script's imports by its tokens. It waits for the runtime, so
  // the tokenizer has to load before that.
  await monaco.editor.colorize('', 'typescript', {}).catch(() => {});

  // A runtime that cannot load, such as offline when it was never used, gives
  // way to the last one picked, then each release from the newest, then alpha,
  // without running anything.
  let runtimeFailed = false;
  try {
    // Only a runtime picked in the editor is remembered, not one a startup
    // address named, so visitors move on when the default does.
    useRuntime(await loading, false);
  } catch (error) {
    runtimeFailed = true;
    let fallbackError = error;
    for (const fallback of new Set(
             [lastVersion, ...releases.slice().reverse(), 'alpha'])) {
      if (fallback === version || !runtimes.has(fallback)) continue;
      try {
        useRuntime(await loadRuntimeWithin(fallback), false);
        break;
      } catch (nextError) {
        fallbackError = nextError;
      }
    }
    if (!runtimeVersion) throw fallbackError;
    console.log(`Could not load the ${
        versionLabel(version)} runtime, so this opens on ${
        versionLabel(runtimeVersion)} for now: ${error.message}`);
  }

  // Load up all scripts so that monaco can check types of multi-file models.
  for (const [filename, content] of Object.entries(getAllScripts())) {
    getModelForScript(filename).setValue(content);
  }

  // Initialize auto typing on monaco editor.
  const typeIndicator = document.querySelector('#type-indicator');
  let typeIndicatorFrame = 0;

  updateTypeIndicator = () => {
    if (!typeIndicator || !autoTypings) return;
    typeIndicator.textContent =
        autoTypings.isResolving ? 'Fetching types...' : '';
    typeIndicatorFrame = autoTypings.isResolving ?
        requestAnimationFrame(updateTypeIndicator) :
        0;
  };

  const showTypeIndicator = () => {
    if (!typeIndicator) return;
    typeIndicator.textContent = 'Fetching types...';
    if (autoTypings && typeIndicatorFrame === 0) {
      typeIndicatorFrame = requestAnimationFrame(updateTypeIndicator);
    }
  };

  const ensureAutoTypings = () => {
    if (!autoTypingsPromise) {
      autoTypingsPromise =
          initializeAutoTypings(showTypeIndicator).catch(error => {
            autoTypingsPromise = null;
            console.error('Failed to initialize auto typings:', error);
          });
    }
    return autoTypingsPromise;
  };

  // Start fetching enhancements once the first run has its files, or on first
  // interaction so suggestions are ready when the user begins typing.
  editing.then(() => {
    // Start downloads in background; don't block editor interactivity.
    ensureMonacoContributionsLoaded().catch(error => {
      console.error('Failed to load Monaco contributions:', error);
    });
    ensureAutoTypings();
  });
  editor.onDidFocusEditorText(() => startEditing());
  editor.onDidType(() => startEditing());

  // Without a saved current name, the first example.
  let currentName = exampleFunctions.keys().next().value;

  for (let i = 0; i < window.localStorage.length; i++) {
    const key = nthKey(i);
    if (!key) continue;
    if (key === 'currentName') {
      currentName = getScript(key);
    } else if (key === 'safe') {
      autoExecute = getScript(key) !== 'false';
    } else {
      listScript(key);
    }
  }

  if (locationHash && !fragment && sharedPayload) {
    console.log('Could not read the shared model from the URL.');
  }

  let openName = currentName;
  if (sharedWorkspace) {
    autoExecute = true;
    openName = listWorkspace();
    setScriptRuntime(openName, version);
  } else if (fragment.length > 0) {
    const codeIdx = fragment.indexOf(CODE_START);
    if (codeIdx != -1) {
      autoExecute = true;
      const name = fragment.substring(0, codeIdx);
      openName =
          newItem(fragment.substring(codeIdx + CODE_START.length), name).name;
      setScriptRuntime(openName, version);
      if (unversionedLink) unversionedScript = openName;
    } else {
      if (fragment != currentName) {
        autoExecute = true;
      }
      openName = fragment;
    }
  }
  // While its runtime cannot load, a saved script opens held. A name that is
  // neither saved nor an example here opens the first example rather than an
  // empty script.
  const requestedName = openName;
  if (runtimeFailed) {
    if (getScript(openName) != null) {
      heldScript = {name: openName, version};
    } else if (readOnlySource(openName) == null) {
      openName = exampleFunctions.keys().next().value;
    }
  }
  editor.onDidChangeModelContent(e => {
    const activeName = currentFileElement.textContent;

    // The user switched models. Suppress all model-content events produced
    // while Monaco installs the selected model, not just the first one.
    if (switchingModel === editor.getModel()) return;

    // monaco-editor-auto-typings loaded types.  Do nothing.
    if (autoTypings?.isResolving && e.isFlush) {
      return;
    }

    // The user edited an example, or a script of a shared workspace.
    // Copy it into a new script.
    if (isExample) {
      const original = readOnlySource(activeName);
      const code = editor.getValue();
      if (code === original) return;

      const selections = editor.getSelections();
      const copy = newItem(code);
      // Record the first edit in the copy's undo history. A single typing
      // action can emit several changes, so use the resulting text.
      const model = getModelForScript(copy.name);
      model.setValue(original);
      model.pushEditOperations(
          selections, [{range: model.getFullModelRange(), text: code}],
          () => selections);
      model.pushStackElement();
      // The copy starts as the example, so it keeps the example's model.
      if (output.name === activeName) output.name = copy.name;
      if (runName === activeName) runName = copy.name;
      // Outside the workspace the same code can make another model, so undo
      // doesn't bring back the code of this one.
      if (sharedFiles.has(activeName)) output.code = runCode = null;
      copy.button.click();
      editor.setSelections(selections);
      return;
    }

    // And if we're here, the user made an edit.
    unsavedEdits = true;
    updateRunButton();
  });

  // On a first visit the viewer already has this script's model.
  if (mv.src) output.name = openName;
  // The script's name takes the place of the link that opened it, so Back does
  // not open the link again.
  history.replaceState(null, '', linkHash(openName));
  switchTo(openName);
  // Once it shows, the first run keeps the view.
  resetCamera = !mv.loaded;
  // Otherwise the address keeps what was asked for, so a reload tries again.
  if (runtimeFailed && !heldScript) {
    history.replaceState(
        null, '',
        locationHash ? '#' + locationHash :
                       `#v=${version}&${encodeURIComponent(requestedName)}`);
  }

  window.onresize = () => {
    editor.layout({});
  };
  // Nothing runs on a runtime the script was not meant for.
  return !runtimeFailed;
};

createEditor().then(
    canRun => {
      versionPicker.disabled = false;
      initializeRun(autoExecute && canRun);
    },
    error => {
      // Keep the model of a first visit from covering the message.
      mv.reveal = 'manual';
      mv.showPoster();
      poster.textContent = `Could not load the editor: ${error.message}`;
      endFirstLoad();
    });

async function initializeAutoTypings(showTypeIndicator) {
  const {AutoTypings, JsDelivrSourceResolver, LocalStorageCache} =
      await import('monaco-editor-auto-typings');
  self.window.typecache = new LocalStorageCache();

  // We inject manifoldCAD typings locally above, and text-shaper publishes
  // broken declaration re-exports to non-existent source files. Avoid CDN
  // probes for those packages to keep refreshes quiet.
  // This skip list only affects Monaco auto-typing CDN lookups, not runtime
  // imports.
  const jsDelivrResolver = new JsDelivrSourceResolver();
  const skippedTypingPackages =
      new Set(['manifold-3d', 'manifold-cad', 'text-shaper', '@types/require']);
  const shouldSkipTypingPackage = packageName => {
    return skippedTypingPackages.has(packageName);
  };
  const sourceResolver = {
    resolvePackageJson: async (packageName, version, subPath) => {
      if (shouldSkipTypingPackage(packageName)) return '';
      return jsDelivrResolver.resolvePackageJson(packageName, version, subPath);
    },
    resolveSourceFile: async (packageName, version, path) => {
      if (shouldSkipTypingPackage(packageName)) return '';
      return jsDelivrResolver.resolveSourceFile(packageName, version, path);
    }
  };

  autoTypings = await AutoTypings.create(editor, {
    sourceResolver,
    sourceCache: self.window.typecache,
    // Conservative limits: resolve shallow imports while avoiding deep fetch
    // fan-out that adds noise and slows editor/offline workflows.
    packageRecursionDepth: 1,
    fileRecursionDepth: 2,
    onUpdate: update => {
      if (update.type === 'ResolveNewImports') {
        showTypeIndicator();
      }
    },
    onError: e => {
      if (String(e?.message ?? e).includes('Not implemented yet')) {
        return;
      }
      console.error(e);
    }
  });
  updateTypeIndicator();
}

// Viewer additions -----------------------------------------------------
const mv = document.querySelector('model-viewer');
const scene =
    mv[Object.getOwnPropertySymbols(mv).find(x => x.description === 'scene')];

const animationContainer = document.querySelector('#animation');
let showEdges = false;

const camera = {
  orbit: null,
  target: null,
  fov: 0,
};

mv.addEventListener('before-render', async () => {
  if (resetCamera) {
    mv.fieldOfView = 'auto';
    await mv.updateComplete;
    mv.cameraOrbit = 'auto auto auto';
    mv.maxCameraOrbit = 'auto 180deg auto';
    mv.cameraTarget = 'auto auto auto';
    resetCamera = false;
  } else {
    scene.setTarget(camera.target.x, camera.target.y, camera.target.z);
    mv.cameraOrbit = camera.orbit.toString();
    mv.fieldOfView = camera.fov.toString() + 'deg';
  }
  mv.jumpCameraToGoal();
});

mv.addEventListener('load', () => {
  const hasAnimation = mv.availableAnimations.length > 0;
  animationContainer.style.display = hasAnimation ? 'flex' : 'none';
  if (hasAnimation) {
    play();
  }
  updateOrientationGrid();
  syncEdgeToggleButton();
  if (showEdges) {
    setEdgesVisible(true);
  }
});

// Animation ------------------------------------------------------------
const playButton = document.querySelector('#play');
const scrubber = document.querySelector('#scrubber');
let paused = false;

function play() {
  mv.play();
  playButton.classList.remove('play');
  playButton.classList.add('pause');
  playButton.setAttribute('aria-label', 'Pause animation');
  paused = false;
  scrubber.classList.add('hide');
}

function pause() {
  mv.pause();
  playButton.classList.remove('pause');
  playButton.classList.add('play');
  playButton.setAttribute('aria-label', 'Play animation');
  paused = true;
  scrubber.max = mv.duration;
  scrubber.value = mv.currentTime;
  scrubber.classList.remove('hide');
}

playButton.onclick = function() {
  if (paused) {
    play();
  } else {
    pause();
  }
};

scrubber.oninput = function() {
  mv.currentTime = scrubber.value;
};

// Wireframe ------------------------------------------------------------
const edgeToggle = document.getElementById('edgesToggle');
const EDGE_KEY = 'edgeLines';
const EDGE_OVERLAY_FLAG = '__isEdgeOverlay';

edgeToggle.addEventListener('click', () => {
  showEdges = !showEdges;
  syncEdgeToggleButton();
  setEdgesVisible(showEdges);
});

function syncEdgeToggleButton() {
  edgeToggle.setAttribute('aria-pressed', String(showEdges));
  edgeToggle.classList.toggle('green', showEdges);
}

function setEdgesVisible(visible) {
  const root = scene.model ?? scene;
  root.traverse((obj) => {
    if (obj.userData?.[ORIENTATION_GRID_FLAG]) return;
    if (obj.userData?.[EDGE_OVERLAY_FLAG]) return;

    if (obj.isMesh) {
      // Fix wireframe z-fighting.
      obj.material.polygonOffset = visible;
      obj.material.polygonOffsetFactor = 4;
      obj.material.polygonOffsetUnits = 4;

      if (visible && !obj.userData[EDGE_KEY]) {
        const material = new MeshBasicMaterial({
          color: 0x111111,
          wireframe: true,
          toneMapped: false,
        });

        let edgeLines;
        if (obj.isSkinnedMesh) {
          edgeLines = new SkinnedMesh(obj.geometry, material);
          edgeLines.bind(obj.skeleton, obj.bindMatrix);
          edgeLines.bindMatrix.copy(obj.bindMatrix);
          edgeLines.bindMatrixInverse.copy(obj.bindMatrixInverse);
        } else {
          edgeLines = new Mesh(obj.geometry, material);
          edgeLines.morphTargetInfluences = obj.morphTargetInfluences;
          edgeLines.morphTargetDictionary = obj.morphTargetDictionary;
        }

        edgeLines.userData[EDGE_OVERLAY_FLAG] = true;
        obj.add(edgeLines);
        obj.userData[EDGE_KEY] = edgeLines;
      }

      const edgeLines = obj.userData[EDGE_KEY];
      if (edgeLines) {
        edgeLines.visible = visible;
      }
    }
  });

  scene.queueRender?.();
}

const ORIENTATION_GRID_FLAG = '__isOrientationGrid';
const ORIENTATION_GRID_KEY = '__orientationGrid';

// Appearance ---------------------------------------------------------
const themeKey = 'manifoldcad-theme';
const systemDark = matchMedia('(prefers-color-scheme: dark)');
const themeButton = document.querySelector('#theme');
const isDark = () => document.documentElement.dataset.theme === 'dark';
const editorTheme = () => isDark() ? 'manifold-dark' : 'manifold-light';
const axisLabelColor = () => isDark() ? 0xffffff : 0x000000;

function syncAppearance() {
  themeButton.setAttribute('aria-pressed', String(isDark()));
  themeButton.title =
      isDark() ? 'Switch to light theme' : 'Switch to dark theme';
  document.querySelector('meta[name="theme-color"]').content =
      getComputedStyle(document.querySelector('.header')).backgroundColor;
  if (editor) monaco.editor.setTheme(editorTheme());

  // Only the labels sit outside the fixed grid on the page background.
  const grid = (scene.model ?? scene).userData[ORIENTATION_GRID_KEY];
  if (!grid) return;
  for (const child of grid.children) {
    if (child.userData.isAxisLabel)
      child.material.color.setHex(axisLabelColor());
  }
  scene.queueRender?.();
}

function restoreTheme() {
  let choice;
  try {
    choice = localStorage.getItem(themeKey);
  } catch {
    // Use the system preference when storage is unavailable.
  }
  document.documentElement.dataset.theme =
      choice === 'dark' || choice === 'light' ? choice :
      systemDark.matches                      ? 'dark' :
                                                'light';
  syncAppearance();
}

themeButton.addEventListener('click', () => {
  const theme = isDark() ? 'light' : 'dark';
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(themeKey, theme);
  } catch {
    // A full store should not prevent changing this tab.
  }
  syncAppearance();
});
systemDark.addEventListener('change', restoreTheme);
window.addEventListener('storage', event => {
  if (event.key === themeKey || event.key === null) restoreTheme();
});
syncAppearance();

// Orientation Grid --------------------------------------------------
function ceilNiceNumber(value) {
  const positiveValue = Math.max(value, 1e-9);
  const exponent = Math.ceil(Math.log10(positiveValue));
  return 10 ** exponent;
}

function formatMetricLength(meters) {
  const trim = x => x.toFixed(0);
  const absMeters = Math.abs(meters);
  if (absMeters >= 10) {
    return `${trim(meters)} m`;
  }
  if (absMeters >= 0.1) {
    return `${trim(meters * 100)} cm`;
  }
  if (absMeters >= 0.01) {
    return `${trim(meters * 1000)} mm`;
  }
  return `${trim(meters * 1e6)} µm`;
}

function createAxisLabelMesh(text, size) {
  const canvas = document.createElement('canvas');
  const canvasSize = 128;
  canvas.width = 2 * canvasSize;
  canvas.height = canvasSize;
  const context = canvas.getContext('2d');
  if (!context) return null;

  context.clearRect(0, 0, 2 * canvasSize, canvasSize);
  context.fillStyle = 'rgba(255,255,255,0.8)';
  context.textAlign = 'center';
  context.textBaseline = 'middle';

  const lines = String(text).split('\n').filter(Boolean);
  context.font = '700 52px "Arial", sans-serif';

  const lineHeight = 60;
  const startY = (canvasSize / 2) - ((lines.length - 1) * lineHeight / 2);
  lines.forEach((line, index) => {
    context.fillText(line, canvasSize, startY + (index * lineHeight));
  });

  const texture = new CanvasTexture(canvas);
  texture.needsUpdate = true;
  const material = new MeshBasicMaterial({
    color: axisLabelColor(),
    map: texture,
    transparent: true,
    side: 2,
    toneMapped: false,
    depthWrite: false,
  });
  const mesh = new Mesh(new PlaneGeometry(2 * size, size), material);
  mesh.userData[ORIENTATION_GRID_FLAG] = true;
  mesh.userData.isAxisLabel = true;
  mesh.rotation.x = -Math.PI / 2;
  return mesh;
}

function createGridLinesGeometry(gridHalfExtent, numLines, spacing) {
  const vertices = [];
  const epsilon = spacing * 0.001;
  for (let i = 1; i <= numLines; i++) {
    const coordinate = i * spacing;
    vertices.push(
        -gridHalfExtent, 0, coordinate, gridHalfExtent, 0, coordinate);
    vertices.push(
        coordinate, 0, -gridHalfExtent, coordinate, 0, gridHalfExtent);
    vertices.push(
        -gridHalfExtent, 0, -coordinate, gridHalfExtent, 0, -coordinate);
    vertices.push(
        -coordinate, 0, -gridHalfExtent, -coordinate, 0, gridHalfExtent);
  }
  if (vertices.length === 0) return null;
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(vertices, 3));
  return geometry;
}

function disposeOrientationGrid(grid) {
  if (!grid) return;

  grid.traverse(obj => {
    if (obj.geometry) {
      obj.geometry.dispose();
    }

    const material = obj.material;
    if (!material) return;

    const materials = Array.isArray(material) ? material : [material];
    for (const currentMaterial of materials) {
      const map = currentMaterial.map;
      if (map) {
        map.dispose();
      }
      currentMaterial.dispose();
    }
  });
}

function updateOrientationGrid() {
  const root = scene.model ?? scene;
  const previousGrid = root.userData[ORIENTATION_GRID_KEY];
  if (previousGrid) {
    disposeOrientationGrid(previousGrid);
    previousGrid.removeFromParent();
    delete root.userData[ORIENTATION_GRID_KEY];
  }

  const center = mv.getBoundingBoxCenter();
  const extent = mv.getDimensions();
  const maxDim = Math.max(extent.x, extent.y, extent.z);

  if (center.y - extent.y / 2 > 0) {
    mv.setAttribute('shadow-intensity', '0');
  } else {
    mv.setAttribute('shadow-intensity', '1');
  }

  const extentX = Math.max(
      Math.abs(center.x + extent.x / 2), Math.abs(center.x - extent.x / 2));
  const extentZ = Math.max(
      Math.abs(center.z + extent.z / 2), Math.abs(center.z - extent.z / 2));
  const modelHalfExtent = Math.max(extentX, extentZ);
  const paddedHalfExtent = modelHalfExtent * 1.2;
  const minorStep = ceilNiceNumber(paddedHalfExtent / 50);
  const numMinor = Math.ceil(paddedHalfExtent / minorStep);
  const gridHalfExtent = numMinor * minorStep;
  const maxGridDimension = gridHalfExtent * 2;

  const minorGeometry =
      createGridLinesGeometry(gridHalfExtent, numMinor, minorStep);
  const majorGeometry =
      createGridLinesGeometry(gridHalfExtent, numMinor / 10, 10 * minorStep);

  const grid = new Group();
  grid.userData[ORIENTATION_GRID_FLAG] = true;
  grid.renderOrder = 2;
  // Avoid shadow clash with animation
  grid.position.y = -0.0005 * maxDim;

  const gridPlane = new Mesh(
      new PlaneGeometry(maxGridDimension, maxGridDimension),
      new MeshBasicMaterial({
        // Match black at 10% over white. Fill only the remaining alpha
        // behind the model and shadow, even for parts below the grid.
        color: 0xe5e5e5,
        transparent: true,
        blending: CustomBlending,
        blendSrc: OneMinusDstAlphaFactor,
        blendDst: OneFactor,
        depthTest: false,
        side: 2,
        depthWrite: false,
        toneMapped: false,
      }));
  gridPlane.rotation.x = -Math.PI / 2;
  gridPlane.userData[ORIENTATION_GRID_FLAG] = true;
  gridPlane.userData.noHit = true;  // using <model-viewer>'s internals
  grid.add(gridPlane);

  if (minorGeometry) {
    // Many lines would add up to a dark floor, so they get lighter.
    const opacity = 0.4 * Math.min(1, 10 / numMinor);
    const minorLines = new LineSegments(minorGeometry, new LineBasicMaterial({
                                          color: 0,
                                          transparent: true,
                                          opacity,
                                          depthWrite: false,
                                          toneMapped: false,
                                        }));
    minorLines.userData[ORIENTATION_GRID_FLAG] = true;
    minorLines.userData.noHit = true;  // using <model-viewer>'s internals
    grid.add(minorLines);
  }

  if (majorGeometry) {
    const majorLines = new LineSegments(majorGeometry, new LineBasicMaterial({
                                          color: 0,
                                          transparent: true,
                                          opacity: 0.8,
                                          depthWrite: false,
                                          toneMapped: false,
                                        }));
    majorLines.userData[ORIENTATION_GRID_FLAG] = true;
    majorLines.userData.noHit = true;  // using <model-viewer>'s internals
    grid.add(majorLines);
  }

  const axisStripWidth = maxGridDimension * 0.005;
  const axisMaterial = new MeshBasicMaterial({
    color: 0,
    transparent: true,
    opacity: 0.85,
    side: 2,
    depthWrite: false,
    toneMapped: false,
  });

  const xAxis = new Mesh(
      new PlaneGeometry(maxGridDimension, axisStripWidth),
      axisMaterial.clone());
  xAxis.rotation.x = -Math.PI / 2;
  xAxis.userData[ORIENTATION_GRID_FLAG] = true;
  xAxis.userData.noHit = true;  // using <model-viewer>'s internals
  grid.add(xAxis);

  const yAxis = new Mesh(
      new PlaneGeometry(axisStripWidth, maxGridDimension),
      axisMaterial.clone());
  yAxis.rotation.x = -Math.PI / 2;
  yAxis.userData[ORIENTATION_GRID_FLAG] = true;
  yAxis.userData.noHit = true;  // using <model-viewer>'s internals
  grid.add(yAxis);

  const labelHeight = maxGridDimension * 0.07;
  const axisDimensionLabel = formatMetricLength(gridHalfExtent);

  const xLabel = createAxisLabelMesh(`+X\n${axisDimensionLabel}`, labelHeight);
  if (xLabel) {
    xLabel.position.set(gridHalfExtent + labelHeight, 0, 0);
    grid.add(xLabel);
  }

  const yLabel = createAxisLabelMesh(`+Y\n${axisDimensionLabel}`, labelHeight);
  if (yLabel) {
    yLabel.position.set(0, 0, -(gridHalfExtent + labelHeight / 2));
    grid.add(yLabel);
  }

  root.add(grid);
  root.userData[ORIENTATION_GRID_KEY] = grid;

  scene.queueRender?.();
}

// Execution ------------------------------------------------------------
const consolePane = document.querySelector('#console');
const consoleElement = document.querySelector('#console-log');

// Lines for the console wait here for the next frame. Adding each one on its
// own would lay out the whole log again for every line.
let pendingLines = '';

function addLine(line) {
  if (!pendingLines) requestAnimationFrame(showPendingLines);
  pendingLines += line + '\r\n';
}

function showPendingLines() {
  if (!pendingLines) return;
  consoleElement.append(pendingLines);
  pendingLines = '';
  consolePane.scrollTop = consolePane.scrollHeight;
}

const oldLog = console.log;
console.log = function(message) {
  addLine(message);
  showPendingLines();
  oldLog(message);
};

function clearConsole() {
  pendingLines = '';
  consoleElement.textContent = '';
}

function enableCancel() {
  runButton.setAttribute('aria-label', 'Cancel run');
  runButton.title = 'Cancel run';
  runButton.firstChild.style.visibility = 'hidden';
  runButton.classList.add('red', 'cancel');
}

function disableCancel() {
  runButton.firstChild.style.visibility = 'visible';
  runButton.classList.remove('red', 'cancel');
  runButton.removeAttribute('aria-label');
  runButton.removeAttribute('title');
}

function finishRun() {
  runLoading = false;
  endFirstLoad();
  disableCancel();
  showPendingLines();
  const log = consoleElement.textContent;
  // Remove "Running..."
  consoleElement.textContent = log.substring(log.indexOf('\n') + 1);
  updateThreeMFButton();
  endFirstRun();
}

// The latest model, the script that made it, and the worker that holds it.
// The 3MF is made only when Save 3MF asks for it.
const output = {
  name: null,
  code: null,
  worker: null,
  glbURL: null,
  threeMFURL: null
};
// Counts the models output has held, so that a 3MF made for one is not taken
// for a later one.
let outputGeneration = 0;
// The 3MF asked of a worker that has not answered yet: {worker, generation}.
let threeMFRequest = null;
// The script the latest run was started for.
let runName = null;
let runCode = null;
// Whether the latest run is still loading what it needs, such as esbuild.wasm.
let runLoading = false;

// Undo can return to the code that produced the current model.
function updateRunButton() {
  if (runButton.classList.contains('cancel')) return;
  runButton.disabled = output.code !== null &&
      editor.getModel().getValueLength() === output.code.length &&
      editor.getValue() === output.code;
}

function clearOutput() {
  if (output.glbURL) URL.revokeObjectURL(output.glbURL);
  if (output.threeMFURL) URL.revokeObjectURL(output.threeMFURL);
  output.name = null;
  output.code = null;
  output.worker = null;
  output.glbURL = null;
  output.threeMFURL = null;
  ++outputGeneration;
  glbButton.disabled = true;
  updateThreeMFButton();
}

// Save 3MF is ready when Save GLB is. A 3MF is not made during a run, nor
// asked for again before the last request is answered.
function updateThreeMFButton() {
  const exporting = threeMFRequest?.generation === outputGeneration;
  threemfButton.textContent = exporting ? 'Exporting 3MF...' : 'Save 3MF';
  threemfButton.disabled = glbButton.disabled || threeMFRequest != null ||
      (!output.threeMFURL && runButton.classList.contains('cancel'));
}

// Start a runtime's worker. Resolves to it once it is ready, or rejects if it
// fails to load.
function startWorker(runtime) {
  workerFiles.add(runtime.manifoldWasm);
  const worker = new Worker(runtime.worker, {type: 'module'});
  return new Promise((resolve, reject) => {
    const fail = message => {
      worker.terminate();
      reject(new Error(message));
    };
    worker.onerror = event => fail(event.message || `${runtime.worker} failed`);
    worker.onmessage = ({data}) => {
      if (data?.type === 'ready') {
        worker.onerror = null;
        worker.onmessage = onWorkerMessage;
        resolve(worker);
      } else if (data?.type === 'error') {
        fail(`${data.name}: ${data.message}`);
      }
    };
    worker.postMessage({
      type: 'initialize',
      esbuildWasmUrl,
      manifoldWasmUrl: runtime.manifoldWasm,
    });
  });
}

// Replace the current runtime's worker with a fresh one.
function restartWorker() {
  manifoldWorker.then(worker => worker.terminate(), () => {});
  // The old worker's files and model go with it, and it answers nothing more.
  threeMFRequest = null;
  clearOutput();
  manifoldWorker = startWorker(runtimes.get(runtimeVersion));
  manifoldWorker.catch(error => {
    console.log(`The ${versionLabel(runtimeVersion)} runtime did not restart: ${
        error.message}`);
  });
}

function onWorkerMessage(e) {
  const message = e.data;

  // A run's first message comes when its script is about to start. Only now can
  // the script hang or crash the page, which must not start it again then.
  if (runLoading) {
    runLoading = false;
    setScript('safe', 'false');
    endFirstLoad();
  }

  // The worker makes a 3MF in one step, so its answer comes before that of
  // anything asked after it. If the 3MF fails, the model is still good.
  // This holds only while the 3MF exporter never really awaits (it uses
  // zipSync): the worker's onmessage handlers are not serialized. An exporter
  // that awaits would let a Run start mid-export, and its error would be taken
  // for the 3MF's. That would need a request id echoed by the worker, but the
  // published runtimes send none, so this fallback would still be needed.
  if (message?.type === 'error' && threeMFRequest?.worker === e.target) {
    const {generation} = threeMFRequest;
    threeMFRequest = null;
    if (generation === outputGeneration) {
      console.log(`Save 3MF failed: ${message.name}: ${message.message}`);
    }
    updateThreeMFButton();

  } else if (message?.type === 'error') {
    // Clean up.
    setScript('safe', 'false');
    finishRun();

    // Show errors.  If the stack trace makes more sense, show that.
    const errorText = `${message.name}: ${message.message}`;
    const error = document.createElement('span');
    error.className = 'error';
    error.textContent =
        message.stack?.startsWith(errorText) ? message.stack : errorText;
    consoleElement.append(error, '\r\n');
    consolePane.scrollTop = consolePane.scrollHeight;
    mv.showPoster();
    poster.textContent = 'Error';
    animationContainer.style.display = 'none';

    runButton.disabled = false;

    // Start all over again.  Stop the old worker first, or it stays alive
    // with its wasm memory after every error.
    restartWorker();

  } else if (message?.type === 'log') {
    const logMessage = String(message.message ?? '');
    // Hide noisy per-module CDN fetch traces, keep other worker logs.
    if (!logMessage.startsWith('Fetching http')) {
      addLine(logMessage);
    }

  } else if (message?.type === 'done') {
    setScript('safe', 'true');
    finishRun();
    // The script was switched away from while it ran.
    if (runName !== currentFileElement.textContent) return;
    e.target.postMessage({type: 'export', extension: 'glb'});
    // The saved files are out of date until the new ones come.
    glbButton.disabled = true;
    updateThreeMFButton();
    // The script may have changed while the worker was evaluating it.
    output.code = runCode;
    updateRunButton();

  } else if (message?.type === 'blob' && message.extension === '3mf') {
    // Keep a 3MF only if it was asked for, of this worker, for this model.
    const request = threeMFRequest;
    if (request?.worker === e.target) threeMFRequest = null;
    if (request?.worker === e.target &&
        request.generation === outputGeneration) {
      output.threeMFURL = message.blobURL;
      saveThreeMF();
    } else {
      URL.revokeObjectURL(message.blobURL);
    }
    updateThreeMFButton();

  } else if (message?.type === 'blob') {
    // The worker answers in order, so files that come during a run are from
    // an earlier one.
    if (runButton.classList.contains('cancel') ||
        runName !== currentFileElement.textContent) {
      URL.revokeObjectURL(message.blobURL);
      return;
    }
    output.name = runName;
    if (message.extension === 'glb') {
      if (output.glbURL) URL.revokeObjectURL(output.glbURL);
      // A 3MF of the model before is not this one's.
      if (output.threeMFURL) URL.revokeObjectURL(output.threeMFURL);
      output.threeMFURL = null;
      output.worker = e.target;
      ++outputGeneration;
      output.glbURL = message.blobURL;
      glbButton.disabled = false;
      updateThreeMFButton();
      // Record view to maintain on reload
      camera.orbit = mv.getCameraOrbit();
      camera.target = mv.getCameraTarget();
      camera.fov = mv.getFieldOfView();
      mv.fieldOfView = 'auto';

      mv.src = output.glbURL;
    }
  }
}

async function run() {
  saveCurrent();
  runLoading = true;
  enableCancel();
  updateThreeMFButton();
  clearConsole();
  console.log('Running...');
  const files = {};
  for (const [filename, contents] of Object.entries(importableScripts())) {
    files[`./${filename}`] = contents;
  }
  runName = currentFileElement.textContent;
  const filename = sharedFiles.get(runName) ?? runName;
  poster.textContent = 'Running...';
  const code = editor.getValue();
  runCode = code;
  let worker;
  try {
    worker = await manifoldWorker;
  } catch (error) {
    finishRun();
    poster.textContent = 'Run to see this model';
    console.log(`The ${versionLabel(runtimeVersion)} runtime is not running: ${
        error.message}`);
    return;
  }
  worker.postMessage({
    type: 'evaluate',
    code,
    filename,
    files,
    jsCDN: 'jsDelivr',
    baseUrl: window.location.href
  });
}

function cancel() {
  restartWorker();
  finishRun();
  poster.textContent = 'Run canceled';
  console.log('Run canceled');
}

runButton.onclick = function() {
  if (runButton.classList.contains('cancel')) {
    cancel();
  } else {
    run();
  }
};

// Save a file of the model. With `make`, a file not made yet is asked for, and
// saved when it comes.
function clickSave(saveButton, extension, outputName, make = null) {
  const container = saveButton.parentElement;
  return () => {
    if (!output[outputName] && !make) return;
    const oldSave = saveContainer.firstElementChild;
    if (oldSave !== container) {
      saveDropdown.insertBefore(oldSave, saveDropdown.firstElementChild);
      saveContainer.insertBefore(container, saveDropdown);
      container.appendChild(saveArrow.parentElement);
    }
    if (!output[outputName]) {
      make();
      return;
    }
    const link = document.createElement('a');

    link.download = `${output.name.trim() || 'manifold'}.${extension}`;

    link.href = output[outputName];
    link.click();
  };
}

const glbButton = document.querySelector('#glb');
glbButton.onclick = clickSave(glbButton, 'glb', 'glbURL');

// Ask the worker that holds the model for its 3MF.
function requestThreeMF() {
  if (!output.worker || threeMFRequest || threemfButton.disabled) return;
  output.worker.postMessage({type: 'export', extension: '3mf'});
  threeMFRequest = {worker: output.worker, generation: outputGeneration};
  updateThreeMFButton();
}

const threemfButton = document.querySelector('#threemf');
const saveThreeMF =
    clickSave(threemfButton, '3mf', 'threeMFURL', requestThreeMF);
threemfButton.onclick = saveThreeMF;