// Browser test for the editor: runtimes per version, links, and offline use
// through the service worker. The build is served below /manifold/, like a
// project site, so every path the editor uses must be relative.
import {existsSync} from 'node:fs';
import {readFile, stat} from 'node:fs/promises';
import {createServer} from 'node:http';
import {extname, relative, resolve} from 'node:path';
import {deflateSync, inflateSync} from 'node:zlib';
import puppeteer from 'puppeteer-core';

const host = 'manifoldcad.test';
const prefix = '/manifold/';
const dist = resolve('dist');
const chrome = process.env.CHROME_BIN ?? '/usr/bin/google-chrome';
// Every runtime runs these: they import the API as manifold-3d/manifoldCAD.
const scripts = {
  good: `import {Manifold} from 'manifold-3d/manifoldCAD';
export default Manifold.cube(2);
`,
  legacy: `import {Manifold} from 'manifold-3d/manifoldCAD';
export default Manifold.cube(4);
`,
  bad: `import {Manifold} from 'manifold-3d/manifoldCAD';
throw new Error('deliberate model error');
export default Manifold.cube(1);
`,
  slow: `import {Manifold} from 'manifold-3d/manifoldCAD';
const start = Date.now();
while (Date.now() - start < 60000) {}
export default Manifold.cube(1);
`,
  brief: `import {Manifold} from 'manifold-3d/manifoldCAD';
const start = Date.now();
while (Date.now() - start < 3000) {}
export default Manifold.cube(1);
`,
  chatty: `import {Manifold} from 'manifold-3d/manifoldCAD';
for (let i = 0; i < 10000; i++) console.log(\`line \${i}\`);
export default Manifold.cube(1);
`,
  'open=foo': `import {Manifold} from 'manifold-3d/manifoldCAD';
export default Manifold.cube(3);
`,
  // Saved before runtimes, and opened only through old alpha/ bookmarks.
  unrecorded: `import {Manifold} from 'manifold-3d/manifoldCAD';
export default Manifold.cube(2);
`,
  bare: `import {Manifold} from 'manifold-3d/manifoldCAD';
export default Manifold.cube(6);
`,
  // Runs only where the API exports version, which 3.5.5 does not.
  newer: `import * as api from 'manifold-3d/manifoldCAD';
if (!('version' in api)) throw new Error('this API has no version');
export default api.Manifold.cube(1);
`,
};

if (!existsSync(chrome)) {
  if (process.env.CI) throw new Error(`Chrome not found at ${chrome}`);
  console.log(`offline test skipped: Chrome not found at ${chrome}`);
  process.exit(0);
}

const contentTypes = {
  '.css': 'text/css',
  '.html': 'text/html',
  '.js': 'application/javascript',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
};

const firstExampleOf = version =>
    `First ${version === 'alpha' ? version : 'v' + version}`;

// Offline is 'stall' (requests never answer) or 'drop' (connections close).
// With renamed menus, every menu served names its first entry `First <v>`,
// such as `First v3` or `First alpha`.
function startServer() {
  const sockets = new Set();
  // The files asked for, in order.
  const requested = [];
  let offline = false;
  let renamed = false;
  let held = null;
  const server = createServer(async (request, response) => {
    if (offline === 'stall') return;
    if (offline === 'drop') {
      request.socket.destroy();
      return;
    }
    const url = new URL(request.url, 'http://unused');
    if (!url.pathname.startsWith(prefix)) {
      response.writeHead(404);
      response.end('not found');
      return;
    }
    let name = url.pathname.slice(prefix.length);
    if (name === '' || name.endsWith('/')) name += 'index.html';
    requested.push(name);
    if (held && name.endsWith(held.file)) {
      if (!held.until) return;
      await held.until;
    }
    const file = resolve(dist, name);
    if (relative(dist, file).startsWith('..')) {
      response.writeHead(403);
      response.end();
      return;
    }
    try {
      const info = await stat(file);
      if (!info.isFile()) throw new Error('not a file');
      let body = await readFile(file);
      if (renamed && name.endsWith('examples.json')) {
        const menu = JSON.parse(body);
        menu[0].name = firstExampleOf(
            name === 'examples.json' ? 'alpha' : /v(\d+)/.exec(name)[1]);
        body = JSON.stringify(menu);
      }
      response.writeHead(200, {
        'Cache-Control': 'no-cache',
        'Content-Type':
            contentTypes[extname(file)] ?? 'application/octet-stream',
      });
      response.end(body);
    } catch {
      response.writeHead(404);
      response.end('not found');
    }
  });
  server.on('connection', socket => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
  });
  return new Promise(resolveServer => server.listen(0, '127.0.0.1', () => {
    resolveServer({
      origin: `http://${host}:${server.address().port}`,
      requested,
      setOffline: mode => {
        offline = mode;
      },
      renameMenus: on => {
        renamed = on;
      },
      // Hold this file's responses until the promise resolves, if provided.
      hold: (file, until) => {
        held = file ? {file, until} : null;
      },
      stop: () => new Promise(resolveStop => {
        for (const socket of sockets) socket.destroy();
        server.close(resolveStop);
      }),
    });
  }));
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

// The current runtime, from the Docs link that follows it.
const runtimeOf = page => page.$eval(
    '#docs',
    docs =>
        /\/docs\/(?:v(\d+)|(alpha))\/jsuser\/$/.exec(docs.href)?.slice(1).find(
            Boolean));
const consoleText = page => page.$eval('#console-log', log => log.textContent);
const current = page => page.$eval('#current', name => name.textContent);
const viewerSrc = page => page.$eval('#viewer', viewer => viewer.src);
// Each saved script's recorded runtime, by name.
const storedRuntimes = page => page.evaluate(() => {
  const prefix = 'manifoldcad-runtime:';
  return Object.fromEntries(
      Object.keys(localStorage)
          .filter(key => key.startsWith(prefix))
          .map(key => [key.slice(prefix.length), localStorage.getItem(key)]));
});

async function waitForEditor(page) {
  await page.waitForFunction(
      () => !document.querySelector('#version').disabled, {timeout: 60000});
}

// Wait for the run that is going on or about to start to end, and say how.
async function settle(page, previous) {
  const result = await page.waitForFunction(previous => {
    const button = document.querySelector('#compile');
    const poster = document.querySelector('#poster').textContent.trim();
    const viewer = document.querySelector('#viewer').src;
    if (button.classList.contains('cancel')) return false;
    if (poster === 'Error') return 'error';
    // A first visit shows a model before its run is done.
    if (viewer?.startsWith('blob:') && viewer !== previous) return 'done';
    return false;
  }, {timeout: 60000, polling: 100}, previous);
  return result.jsonValue();
}

async function choose(page, name) {
  await page.waitForFunction(
      file => [...document.querySelectorAll('#fileDropdown button.item')].some(
          item => item.textContent.trim() === file),
      {timeout: 30000}, name);
  await page.click('#file');
  await page.evaluate(file => {
    const button =
        [...document.querySelectorAll('#fileDropdown button.item')].find(
            item => item.textContent.trim() === file);
    button.click();
  }, name);
  await page.waitForFunction(
      file => document.querySelector('#current').textContent === file, {},
      name);
}

// Choose a script that opens on another runtime, which then runs it.
async function chooseOn(page, name, version) {
  const before = await viewerSrc(page);
  await page.$eval('#poster', poster => poster.textContent = '');
  await choose(page, name);
  await waitForRuntime(page, version);
  return settle(page, before);
}

async function waitForRuntime(page, version) {
  await page.waitForFunction(
      version => document.querySelector('#docs').href.endsWith(
          `/docs/${version === 'alpha' ? version : 'v' + version}/jsuser/`),
      {timeout: 60000}, version);
}

async function run(page) {
  await page.waitForFunction(
      () => !document.querySelector('#compile').disabled &&
          !document.querySelector('#compile').classList.contains('cancel'),
      {timeout: 60000});
  const before = await viewerSrc(page);
  await page.$eval('#poster', poster => poster.textContent = '');
  await page.click('#compile');
  return settle(page, before);
}

// Choose a runtime in the version picker's menu.
async function choosePicker(page, version) {
  await page.click('#version');
  await page.click(`#versionDropdown button[data-version="${version}"]`);
}

// Pick a runtime with the version picker, which runs the script there.
async function pick(page, version) {
  const before = await viewerSrc(page);
  await page.$eval('#poster', poster => poster.textContent = '');
  await choosePicker(page, version);
  await waitForRuntime(page, version);
  return settle(page, before);
}

const consoleNotes = page =>
    page.$eval('#console-notes', notes => notes.textContent);

async function open(page, url) {
  await page.goto('about:blank');
  await page.goto(url, {waitUntil: 'domcontentloaded', timeout: 30000});
}

// Click Save 3MF, and wait for the 3MF it asks for, if any. Says what it
// saved.
const saveThreeMF = page => page.evaluate(async () => {
  const button = document.querySelector('#threemf');
  const before = window.downloads.length;
  button.click();
  const end = Date.now() + 30000;
  while (button.textContent !== 'Save 3MF' && Date.now() < end) {
    await new Promise(done => setTimeout(done, 50));
  }
  return window.downloads.slice(before);
});

// The first bytes of the current GLB and 3MF exports.
async function exportMagic(page) {
  await page.waitForFunction(
      () => !document.querySelector('#threemf').disabled, {timeout: 30000});
  await saveThreeMF(page);
  return page.evaluate(async () => {
    const magic = async url => String.fromCharCode(
        ...new Uint8Array(await (await fetch(url)).arrayBuffer()).slice(0, 4));
    return {
      glb: await magic(document.querySelector('#viewer').src),
      threeMF: await magic(window.downloads.at(-1).href),
    };
  });
}

const editorCode = page =>
    page.evaluate(() => window.monaco.editor.getEditors()[0].getValue());

// Shown if the test fails.
const pageLog = [];

async function newPage(context) {
  const page = await context.newPage();
  // Tall enough that the editor shows each Intro's import line.
  await page.setViewport({width: 1280, height: 1000});
  page.on('pageerror', error => pageLog.push(String(error)));
  page.on('console', message => pageLog.push(message.text()));
  await page.evaluateOnNewDocument(seed => {
    if (!localStorage.getItem('test-seeded')) {
      localStorage.setItem('test-seeded', '1');
      // Saved before runtimes had names, so these run on v3.
      for (const [name, code] of Object.entries(seed)) {
        localStorage.setItem('ManifoldCAD' + name, code);
      }
    }
    window.copied = [];
    Object.defineProperty(navigator, 'clipboard', {
      value: {writeText: async text => window.copied.push(text)},
    });
    self.MonacoEnvironment = {globalAPI: true};
    window.downloads = [];
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function() {
      if (!this.download) return click.call(this);
      window.downloads.push({name: this.download, href: this.href});
    };
  }, scripts);
  return page;
}

// Wait for the service worker to take over and store the page's files and the
// expected worker WASM files.
async function firstVisit(
    page, wasm = ['manifold.wasm', 'esbuild.wasm'], url = site) {
  await page.goto(url, {waitUntil: 'domcontentloaded', timeout: 30000});
  await waitForEditor(page);
  await page.waitForFunction(async (site, wasm) => {
    if (!navigator.serviceWorker.controller) return false;
    const stored = new Set();
    for (const key of await caches.keys()) {
      for (const {url} of await (await caches.open(key)).keys()) {
        stored.add(url);
      }
    }
    const loaded = performance.getEntriesByType('resource')
                       .map(({name}) => name)
                       .filter(name => name.startsWith(site));
    return loaded.every(name => stored.has(name)) &&
        wasm.every(name => [...stored].some(url => url.endsWith(name)));
  }, {timeout: 30000, polling: 100}, site, wasm);
  check(
      await page.evaluate(
          () => performance.getEntriesByType('navigation')[0].type) ===
          'navigate',
      'a first visit reloaded itself');
}

const server = await startServer();
const site = server.origin + prefix;
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: [
    '--no-sandbox',
    // Pages left behind would keep their runtimes in memory.
    '--disable-features=BackForwardCache',
    `--host-resolver-rules=MAP ${host} 127.0.0.1`,
    `--unsafely-treat-insecure-origin-as-secure=${server.origin}`,
  ],
});

try {
  const page = await newPage(browser.defaultBrowserContext());
  const systemTheme = value =>
      page.emulateMediaFeatures([{name: 'prefers-color-scheme', value}]);
  await systemTheme('dark');
  await firstVisit(page);
  // The files the first model needs come before the ones it does not.
  const place = name => server.requested.findIndex(file => file.includes(name));
  for (const later of ['ts.worker-', 'editor.all.js', 'service-worker.js']) {
    check(
        place('esbuild.wasm') < place(later),
        `a first visit loaded ${later} before esbuild.wasm`);
  }
  // The first example's model comes before all of them, and shows before the
  // example can run. The run then makes the same model, and keeps the view.
  check(
      place('first-model.glb') < place('runtime/'),
      'a first visit loaded its runtime before the first model');
  const earlyContext = await browser.createBrowserContext();
  const early = await newPage(earlyContext);
  server.hold('esbuild.wasm');
  await open(early, site + '?no-sw');
  await waitForEditor(early);
  const shown = async () => {
    await early.waitForFunction(
        () => document.querySelector('#viewer').modelIsVisible,
        {timeout: 30000});
    return early.$eval(
        '#viewer',
        viewer => `${viewer.getDimensions()} from ${viewer.getCameraOrbit()}`);
  };
  await shown();
  await early.$eval('#viewer', viewer => {
    viewer.cameraOrbit = '1rad 1rad auto';
    viewer.jumpCameraToGoal();
  });
  const firstModel = await shown();
  server.hold(null);
  // The run still waits for the file held, so start over.
  await early.click('#compile.cancel');
  check(await run(early) === 'done', 'a first visit did not run its script');
  check(
      await shown() === firstModel,
      `the first run changed ${firstModel} to ${await shown()}`);
  await earlyContext.close();
  // A model that needs nothing but manifoldCAD runs without esbuild.wasm. Every
  // release so far waits for it.
  const simpleContext = await browser.createBrowserContext();
  const simple = await newPage(simpleContext);
  server.hold('esbuild.wasm');
  await open(
      simple,
      `${site}?no-sw#v=alpha&` +
          encodeURIComponent(`Shared<code>${scripts.good}`));
  check(
      await settle(simple, '') === 'done',
      'a shared model did not run without esbuild.wasm');
  server.hold(null);
  await simpleContext.close();

  // The first model is still downloading its data when the SW takes control.
  const dataContext = await browser.createBrowserContext();
  const dataVisitor = await newPage(dataContext);
  const dataFile = 'models/moon.glb';
  const dataModel =
      `await (await fetch('${site}${dataFile}')).arrayBuffer();\n` + scripts.good;
  const dataLink =
      site + '#v=alpha&' + encodeURIComponent('Data<code>' + dataModel);
  const compilerUrl = site + 'assets/esbuild.wasm';
  const compilerCached = url => caches.match(url).then(Boolean);
  const compilerStarts = [];
  const dataCdp = await dataVisitor.createCDPSession();
  dataCdp.on('Network.requestWillBeSent', ({request, wallTime}) => {
    if (request.url === compilerUrl) compilerStarts.push(wallTime * 1000);
  });
  await dataCdp.send('Network.enable');
  const beforeData = server.requested.length;
  const data = Promise.withResolvers();
  server.hold(dataFile, data.promise);
  await firstVisit(dataVisitor, ['manifold.wasm'], dataLink);
  check(
      server.requested.slice(beforeData).includes(dataFile) &&
          await dataVisitor.$('#compile.cancel') != null,
      'the first model was not waiting for data');
  await dataVisitor.$eval('#compile.cancel', button => {
    const observer = new MutationObserver(() => {
      if (button.classList.contains('cancel')) return;
      window.runEndedAt = performance.timeOrigin + performance.now();
      observer.disconnect();
    });
    observer.observe(button, {attributes: true, attributeFilter: ['class']});
  });
  // Leave the input pending long enough to catch a delayed eager request.
  await new Promise(done => setTimeout(done, 7000));
  data.resolve();
  server.hold(null);
  check(await settle(dataVisitor, '') === 'done', 'the data model did not run');
  await dataVisitor.waitForFunction(
      compilerCached, {timeout: 30000, polling: 100}, compilerUrl);
  const runEndedAt = await dataVisitor.evaluate(() => window.runEndedAt);
  check(
      compilerStarts.length > 0, 'no compiler request was recorded');
  check(
      compilerStarts.every(start => start >= runEndedAt),
      'esbuild prefetch started while the first model was still downloading');
  await dataContext.close();

  // Leave the first visit before its run ends, but with the SW installed.
  const revisitContext = await browser.createBrowserContext();
  const abandoned = await newPage(revisitContext);
  server.hold(dataFile);
  await firstVisit(abandoned, ['manifold.wasm'], dataLink);
  check(
      await abandoned.$('#compile.cancel') != null &&
          !await abandoned.evaluate(compilerCached, compilerUrl),
      'the first visit did not leave with its run pending and esbuild uncached');
  await abandoned.close();
  server.hold(null);

  // A simple run on an already controlled page fills in the missing compiler.
  const revisit = await newPage(revisitContext);
  await revisit.evaluateOnNewDocument(() => {
    window.startedControlled = navigator.serviceWorker.controller != null;
  });
  await open(
      revisit, site + '#v=alpha&' +
          encodeURIComponent(`Simple<code>${scripts.good}`));
  check(
      await revisit.evaluate(() => window.startedControlled),
      'the revisit did not start under service worker control');
  check(await settle(revisit, '') === 'done', 'the online revisit did not run');
  // Still exercise the offline link if the revisit never fills the cache.
  await revisit.waitForFunction(
      compilerCached, {timeout: 10000, polling: 100}, compilerUrl)
      .catch(error => {
        if (error.name !== 'TimeoutError') throw error;
      });

  server.setOffline('drop');
  const named = `import {Manifold} from 'manifold-cad/manifoldCAD';
export default function make() { return Manifold.cube(2); }
`;
  await open(
      revisit, site + '#v=alpha&' + encodeURIComponent('Named<code>' + named));
  const result = await settle(revisit, '');
  check(
      result === 'done',
      `offline named default after a controlled revisit: ${result}`);
  await revisitContext.close();
  server.setOffline(false);

  check(
      !(await consoleNotes(page)).includes('retired'),
      'the newest release says it will be retired');

  // Until someone drags a divider, the panes have the sizes from the CSS.
  const paneSizes = () => page.$eval('.page', element => {
    const style = getComputedStyle(element);
    return ['--left-pane', '--viewer-pane']
        .map(name => style.getPropertyValue(name).trim())
        .join();
  });
  check(
      await paneSizes() === '50%,75%',
      `the panes of a first visit are ${await paneSizes()}`);

  const cdp = await page.createCDPSession();
  const manifest = await cdp.send('Page.getAppManifest');
  const {installabilityErrors} = await cdp.send('Page.getInstallabilityErrors');
  check(
      !manifest.errors.length && !installabilityErrors.length,
      `not installable: ${
          JSON.stringify([manifest.errors, installabilityErrors])}`);
  check(
      manifest.manifest.id === site,
      `app id ${manifest.manifest.id} is not this site`);

  // A first visit opens Intro on the newest release, and runs it.
  const versions = await page.$$eval(
      '#versionDropdown button', items => items.map(i => i.dataset.version));
  const releases = versions.filter(version => version !== 'alpha');
  const newest = releases.at(-1);
  check(
      versions.includes('3') && versions.at(-1) === 'alpha',
      `picker lists ${versions}`);
  check(
      await page.$eval(
          '#versionDropdown button[data-version=alpha]', i => i.textContent) ===
          '\u03b1',
      'the picker does not show alpha as the Greek letter');
  // The picker's menu opens and closes like the other menus.
  const menuState = () => page.evaluate(
      () =>
          [document.querySelector('#versionDropdown')
               .classList.contains('show'),
           document.querySelector('#version').ariaExpanded]);
  await page.click('#version');
  check(
      JSON.stringify(await menuState()) === '[true,"true"]',
      `the picker did not open: ${await menuState()}`);
  await page.click('#console');
  check(
      JSON.stringify(await menuState()) === '[false,"false"]',
      `a click elsewhere did not close the picker: ${await menuState()}`);
  check(
      await page.$eval('#version-current', label => label.textContent) ===
          'v' + newest,
      'the picker does not show the current runtime');
  check(
      await runtimeOf(page) === newest && await current(page) === 'Intro',
      `first visit opened ${await current(page)} on ${await runtimeOf(page)}`);
  check(await settle(page, '') === 'done', 'Intro did not run');

  // Follow the system until the user chooses a theme.
  const dark = () => page.$eval(
      '#theme', button => button.getAttribute('aria-pressed') === 'true');
  check(await dark(), 'the editor did not start in the system dark theme');
  await systemTheme('light');
  await page.waitForSelector(
      'html[data-theme="light"] #theme[aria-pressed="false"]');
  const menuColours = () => page.evaluate(() =>
      ['.header', '.top-edit', '#theme', '#compile:disabled', '#file']
          .map(selector => {
            const style = getComputedStyle(document.querySelector(selector));
            return [style.backgroundColor, style.color, style.boxShadow].join(' ');
          })
          .join(';'));
  // Dividers sit between the menu and viewer shades. The grips stand out
  // in the opposite direction in each theme.
  const dividersMatchTheme = isDark => page.evaluate(isDark => {
    const rgb = (element, pseudo) =>
        getComputedStyle(element, pseudo).backgroundColor.match(/\d+/g).map(Number);
    const bar = rgb(document.querySelector('.header'));
    const viewer = rgb(document.querySelector('#viewer'));
    return ['#split-x', '#split-y'].every(id => {
      const divider = document.querySelector(id);
      const grip = rgb(divider, '::before');
      return rgb(divider).every((value, i) => isDark ?
          viewer[i] < value && value < bar[i] && value < grip[i] :
          viewer[i] > value && value > bar[i] && value > grip[i]);
    });
  }, isDark);
  await page.hover('#theme');
  const lightMenu = await menuColours();
  check(await dividersMatchTheme(false), 'unexpected light divider colours');
  const orbit = () =>
      page.$eval('#viewer', viewer => viewer.getCameraOrbit().toString());
  await page.$eval('#viewer', viewer => {
    viewer.cameraOrbit = '1rad 1rad auto';
    viewer.jumpCameraToGoal();
  });
  const originalOrbit = await orbit();
  const originalSrc = await viewerSrc(page);
  const originalCode = await editorCode(page);
  await page.focus('#theme');
  await page.keyboard.press('Space');
  check(await dark(), 'the theme did not change');
  check(await menuColours() === lightMenu, 'menu colours changed with theme');
  check(await dividersMatchTheme(true), 'unexpected dark divider colours');
  check(
      await viewerSrc(page) === originalSrc &&
          await orbit() === originalOrbit &&
          await editorCode(page) === originalCode,
      'changing theme disturbed the model, camera or code');

  await page.evaluate(() => {
    localStorage.setItem('leftPanePercent', 40.5);
    localStorage.setItem('viewerPanePercent', 60);
  });
  // The default is not remembered, even after a reload of the address that
  // names it, so a later release becomes the start.
  await page.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  await waitForEditor(page);
  check(
      await paneSizes() === '40.5%,60%',
      `the saved panes came back as ${await paneSizes()}`);
  check(await settle(page, '') === 'done', 'Intro did not run after a reload');
  check(await dark(), 'the manual theme was lost on reload');
  await page.click('#theme');
  await page.click('#split-x');
  await page.keyboard.press('ArrowRight');
  check(
      await paneSizes() === '42.5%,60%', 'keyboard resize moved the wrong pane');
  await page.keyboard.press('Enter');
  check(
      await paneSizes() === '50%,60%',
      'resetting editor width changed viewer height');
  await page.click('#split-y');
  await page.keyboard.press('ArrowUp');
  check(
      await paneSizes() === '50%,58%',
      'clicking the viewer divider did not focus it for keyboard resizing');
  await page.click('#split-y', {count: 2});
  check(
      await paneSizes() === '50%,75%', 'double-click did not reset the viewer');
  check(
      await page.evaluate(
          () => localStorage.getItem('manifoldcad-last-runtime')) === null,
      'a first visit remembered the default runtime');

  // A single paste into the initial example creates a saved copy.
  check(await current(page) === 'Intro', 'paste test did not start on Intro');
  const runDisabled = () => page.$eval('#compile', button => button.disabled);
  const introCode = await editorCode(page);
  const pasteCode = `import {Manifold} from 'manifold-cad/manifoldCAD';
export default Manifold.cube([12, 8, 4]);
`;
  await page.evaluate(code => {
    const editors = window.monaco.editor.getEditors();
    if (editors.length !== 1) throw new Error('expected one editor');
    editors[0].setValue(code);
  }, pasteCode);
  const newName = await current(page);
  check(newName !== 'Intro', 'a new script was not created from the paste');
  check(!await runDisabled(), 'editing Intro did not enable Run');
  await page.click('#undo');
  check(
      await current(page) === newName && await editorCode(page) === introCode &&
          await runDisabled(),
      'undo did not restore the rendered example in the copy and disable Run');
  await page.click('#redo');
  check(
      await editorCode(page) === pasteCode && !await runDisabled(),
      'redo did not restore the edit and enable Run');
  check(
      await page.evaluate(
          name => localStorage.getItem('ManifoldCAD' + name), newName) ===
          pasteCode,
      `the new script ${newName} was not saved`);
  check(await run(page) === 'done', 'the pasted script did not run');
  check(await runDisabled(), 'Run stayed enabled after rendering the copy');
  await page.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  await waitForEditor(page);
  check(
      await current(page) === newName && await editorCode(page) === pasteCode,
      'the pasted script was not restored after reload');
  check(await settle(page, '') === 'done', 'the pasted script did not rerun');

  // A second tab on the same script, that never edits it, does not overwrite
  // what the first tab saved when it closes.
  const staleTab = await newPage(browser.defaultBrowserContext());
  await open(staleTab, site);
  await waitForEditor(staleTab);
  check(
      await current(staleTab) === newName &&
          await editorCode(staleTab) === pasteCode,
      'a second tab did not open the same script');
  // If a tab closes while its script runs, the page takes it for a crash, and
  // does not run the script at the next visit.
  check(
      await settle(staleTab, '') === 'done',
      'the script did not run in a second tab');
  await page.bringToFront();
  const editedCode = pasteCode.replace('[12, 8, 4]', '[4, 8, 12]');
  await page.evaluate(
      code => window.monaco.editor.getEditors()[0].setValue(code), editedCode);
  check(await run(page) === 'done', 'the edited script did not run');
  const savedCode = () => page.evaluate(
      name => localStorage.getItem('ManifoldCAD' + name), newName);
  check(await savedCode() === editedCode, 'the edit was not saved');
  // The first tab then picks another runtime for the script.
  const savedRuntime = async () => (await storedRuntimes(page))[newName];
  const staleRuntime = await runtimeOf(staleTab);
  const chosenRuntime = staleRuntime === 'alpha' ? '4' : 'alpha';
  check(
      await pick(page, chosenRuntime) === 'done',
      'the edited script did not run after a runtime switch');
  check(
      await savedRuntime() === chosenRuntime,
      'the newer runtime choice was not saved');
  await staleTab.goto('about:blank');
  check(
      await savedCode() === editedCode,
      'an unedited second tab overwrote the saved edit when it closed');
  check(
      await savedRuntime() === chosenRuntime,
      'an unedited second tab overwrote the runtime choice when it closed');
  // An address naming the earlier runtime, like an old bookmark, opens the
  // script there for that visit. Running it unchanged keeps the newer choice,
  // but saving an edit saves the runtime the edit ran on.
  await staleTab.bringToFront();
  await open(
      staleTab,
      `${site}#v=${staleRuntime}&${encodeURIComponent(newName)}`);
  await waitForEditor(staleTab);
  check(
      await current(staleTab) === newName &&
          await runtimeOf(staleTab) === staleRuntime,
      'an address naming a runtime did not open the script on it');
  check(
      await settle(staleTab, '') === 'done',
      'the script did not run from an address naming a runtime');
  check(
      await savedRuntime() === chosenRuntime,
      'running an unedited script from an old address changed its runtime');
  // Nor does renaming it there, ended by Enter or by a click elsewhere. The
  // second rename restores the name.
  const rename = async (from, to, finish) => {
    await staleTab.click('#current-edit');
    await staleTab.keyboard.type(to);
    check(
        !await staleTab.$('#fileDropdown.show'),
        'typing the script name opened the file menu');
    await finish();
    check(await current(staleTab) === to, `${from} was not renamed to ${to}`);
    const runtimes = await storedRuntimes(page);
    check(
        runtimes[to] === chosenRuntime && !(from in runtimes),
        `renaming ${from} to ${to} in a second tab left the runtimes ${
            JSON.stringify(runtimes)}`);
    check(
        await page.evaluate(
            name => localStorage.getItem('ManifoldCAD' + name), to) ===
            editedCode,
        `renaming ${from} to ${to} in a second tab changed its code`);
  };
  await rename(newName, 'renamed', () => staleTab.keyboard.press('Enter'));
  await rename('renamed', newName, () => staleTab.click('#console'));
  // Escape leaves the script as it was.
  await staleTab.click('#current-edit');
  await staleTab.keyboard.type('escaped');
  await staleTab.keyboard.press('Escape');
  check(
      await current(staleTab) === newName && await savedCode() === editedCode &&
          await savedRuntime() === chosenRuntime &&
          await page.evaluate(
              () => localStorage.getItem('ManifoldCADescaped')) === null,
      'Escape did not cancel a rename');
  const staleEdit = `${editedCode}// edited on ${staleRuntime}\n`;
  await staleTab.evaluate(
      code => window.monaco.editor.getEditors()[0].setValue(code), staleEdit);
  check(await run(staleTab) === 'done', 'the edit did not run');
  check(
      await savedCode() === staleEdit &&
          await savedRuntime() === staleRuntime,
      'a saved edit did not keep the runtime it ran on');
  await staleTab.close();
  await page.bringToFront();
  check(
      await pick(page, staleRuntime) === 'done',
      'the edited script did not run back on its initial runtime');

  // When the types of an npm import arrive, the editor sets the code again. A
  // tab with no other change still does not overwrite what another tab saved.
  const typesContext = await browser.createBrowserContext();
  const openTyped = async hash => {
    const tab = await newPage(typesContext);
    // The types wait for sendTypes(), and need no network.
    await tab.evaluateOnNewDocument(() => {
      const fetchFile = window.fetch;
      const sent = new Promise(resolve => window.sendTypes = resolve);
      window.fetch = async (url, options) => {
        const file = String(url);
        if (!file.includes('/stub-types')) return fetchFile(url, options);
        window.typesWanted = true;
        await sent;
        const isPackage = file.endsWith('package.json');
        return new Response(
            isPackage ? '{"types": "index.d.ts"}' :
                        'export type Size = number;');
      };
    });
    await open(tab, `${site}?no-sw${hash}`);
    await waitForEditor(tab);
    check(await settle(tab, '') === 'done', 'the typed script did not run');
    await tab.waitForFunction(
        () => window.typesWanted, {timeout: 30000, polling: 100});
    return tab;
  };
  const typedCode = `import type {Size} from 'stub-types';
${pasteCode}`;
  const editingTab = await openTyped(
      `#v=${staleRuntime}&${encodeURIComponent('typed<code>' + typedCode)}`);
  const typesTab = await openTyped('');
  check(
      await current(typesTab) === 'typed' &&
          await editorCode(typesTab) === typedCode,
      'a second tab did not open the typed script');
  await editingTab.bringToFront();
  const newerCode = typedCode.replace('[12, 8, 4]', '[4, 8, 12]');
  // As typed by a user: setValue() here would look like types arriving.
  await editingTab.evaluate(text => {
    const editor = window.monaco.editor.getEditors()[0];
    const range = editor.getModel().getFullModelRange();
    editor.executeEdits('test', [{range, text}]);
  }, newerCode);
  check(
      await run(editingTab) === 'done', 'the edited typed script did not run');
  check(
      await pick(editingTab, chosenRuntime) === 'done',
      'the typed script did not run after a runtime switch');
  const savedTyped = async () => {
    const code = await editingTab.evaluate(
        () => localStorage.getItem('ManifoldCADtyped'));
    return `${code} on ${(await storedRuntimes(editingTab)).typed}`;
  };
  const newer = `${newerCode} on ${chosenRuntime}`;
  check(await savedTyped() === newer, 'the typed script was not saved');
  await typesTab.evaluate(async () => {
    const editor = window.monaco.editor.getEditors()[0];
    const changed = new Promise(done => editor.onDidChangeModelContent(done));
    window.sendTypes();
    await changed;
  });
  await typesTab.goto('about:blank');
  check(
      await savedTyped() === newer,
      `a second tab that only loaded types saved ${await savedTyped()}`);
  await typesContext.close();

  // Start a run and edit the same script in one turn so the worker can't
  // finish before the edit.
  const beforeEdit = await viewerSrc(page);
  await page.evaluate((code, edit) => {
    const editor = window.monaco.editor.getEditors()[0];
    editor.setValue(code);
    document.querySelector('#compile').click();
    editor.setValue(edit);
  }, scripts.good, pasteCode);
  check(await settle(page, beforeEdit) === 'done', 'the first run failed');
  check(!await runDisabled(), 'Run was disabled after editing during a run');
  check(await run(page) === 'done', 'the edited script did not run');
  check(await runDisabled(), 'Run stayed enabled after running the edit');

  await choose(page, 'Intro');
  check(await editorCode(page) === introCode, 'the paste changed Intro');
  check(
      await page.evaluate(() => localStorage.getItem('ManifoldCADIntro')) ===
          null,
      'Intro was saved over in storage');
  check(await run(page) === 'done', 'Intro did not run after switching back');

  // Each runtime opens its own Intro example, which runs and exports.
  const labels = new Map();
  for (const version of versions) {
    if (await runtimeOf(page) !== version) {
      check(
          await pick(page, version) === 'done',
          `Intro did not run on ${version}`);
    }
    const api = version === '3' ? 'manifold-3d/manifoldCAD' :
                                  'manifold-cad/manifoldCAD';
    await page.waitForFunction(
        api => document.querySelector('#editor .view-lines')
                   .textContent.includes(api),
        {timeout: 10000}, api);
    // The menu lists the runtime's examples, in their order.
    const listed = JSON.parse(await readFile(
        resolve(
            dist,
            version === 'alpha' ? 'examples.json' :
                                  `runtime/v${version}/examples.json`),
        'utf8'));
    const menu = await page.$$eval(
        '#fileDropdown .example span', items => items.map(i => i.textContent));
    check(
        JSON.stringify(menu) === JSON.stringify(listed.map(({name}) => name)),
        `the ${version} menu is ${JSON.stringify(menu)}`);
    // The oldest release, while a newer one is here too, says it will retire
    // and names the newest.
    const notes = await consoleNotes(page);
    const retiring = releases.length > 1 && version === releases[0];
    check(
        notes.includes('will be retired') === retiring &&
            notes.includes(`Move scripts on it to v${newest}.`) === retiring,
        `the console notes on ${version}: ${notes}`);
    const magic = await exportMagic(page);
    check(
        magic.glb === 'glTF' && magic.threeMF.startsWith('PK'),
        `exports on ${version}: ${JSON.stringify(magic)}`);
    // The console names the runtime's own version. alpha also names the
    // commit, and links to it.
    const label = await page.$eval('#build-info', info => info.textContent);
    const labelPattern = version === 'alpha' ?
        /^ManifoldCAD (\S+) \([0-9a-f]{7}\)$/ :
        /^ManifoldCAD (\S+)$/;
    const labelVersion = labelPattern.exec(label)?.[1];
    check(
        labelVersion &&
            labelVersion.startsWith(version === 'alpha' ? '' : version + '.'),
        `the console label on ${version} is ${label}`);
    const href = await page.$eval('#build-info', info => info.href);
    check(
        version === 'alpha' ? /\/commit\/[0-9a-f]{40}$/.test(href) : !href,
        `the console label on ${version} links to ${href}`);
    labels.set(version, label);
    check(
        page.url().startsWith(site) && !page.url().includes('alpha/'),
        `picking ${version} left the page: ${page.url()}`);
  }
  check(
      new Set(labels.values()).size === versions.length,
      `runtimes share a console label: ${[...labels.values()]}`);
  const labelOf = page => page.$eval('#build-info', info => info.textContent);
  // A runtime picked in the editor is remembered.
  check(
      await page.evaluate(
          () => localStorage.getItem('manifoldcad-last-runtime')) ===
          versions.at(-1),
      'the picked runtime was not remembered');

  // A script saved before runtimes had names opens on v3, and remembers the
  // runtime it last ran on.
  check(
      await chooseOn(page, 'good', '3') === 'done',
      'an old script did not run on v3');
  check(await pick(page, 'alpha') === 'done', 'good did not run on alpha');
  check(
      (await storedRuntimes(page))?.good === 'alpha',
      `good is stored as ${JSON.stringify(await storedRuntimes(page))}`);
  check(
      await chooseOn(page, 'legacy', '3') === 'done',
      'legacy did not switch back to v3');
  check(
      await chooseOn(page, 'good', 'alpha') === 'done',
      'good did not reopen on alpha');

  // v3 is the 3.5.5 runtime, not this editor's own.
  check(
      await chooseOn(page, 'newer', '3') === 'error' &&
          (await consoleText(page)).includes('this API has no version'),
      'v3 runs a newer API than 3.5.5');
  check(await pick(page, 'alpha') === 'done', 'newer did not run on alpha');

  // A tab that closes does not drop what another tab recorded.
  const otherTab = await newPage(browser.defaultBrowserContext());
  await open(
      otherTab,
      site + '#v=alpha&' + encodeURIComponent('tabbed<code>' + scripts.good));
  await waitForEditor(otherTab);
  check(await settle(otherTab, '') === 'done', 'the tabbed link did not run');
  await otherTab.close();
  // This tab saves the script it leaves.
  const leftModel = await viewerSrc(page);
  await choose(page, 'legacy');
  await waitForRuntime(page, '3');
  check(await settle(page, leftModel) === 'done', 'legacy did not run on v3');
  check(
      (await storedRuntimes(page))?.tabbed === 'alpha',
      `tabbed is stored as ${JSON.stringify(await storedRuntimes(page))}`);

  // Share names the runtime and the site root. It copies the plain link, then
  // the compressed one, which is shorter.
  await page.click('#share');
  await page.waitForFunction(() => window.copied.length === 2);
  const [plain, shared] = await page.evaluate(() => window.copied);
  const source = 'legacy<code>' + scripts.legacy;
  check(
      plain === site + '#v=3&' + encodeURIComponent(source),
      `Share wrote ${plain}`);
  const packed = site + '#v=3&z=';
  check(
      shared.startsWith(packed) && shared.length < plain.length &&
          inflateSync(Buffer.from(shared.slice(packed.length), 'base64url'))
                  .toString() === source,
      `Share then wrote ${shared}`);

  // Errors show their message, and cancel stops a run.
  await choose(page, 'bad');
  check(await run(page) === 'error', 'bad did not fail');
  check(
      await page.$eval(
          '#console-log .error',
          error => error.textContent.includes('deliberate model error')) &&
          !await runDisabled(),
      'a failed run should show the error and allow a retry');
  // Thousands of lines all arrive, and do not block the page: it would take
  // longer than run() waits.
  await choose(page, 'chatty');
  check(await run(page) === 'done', 'chatty did not run');
  const lines = (await consoleText(page))
                    .split(/\r?\n/)
                    .filter(line => line.startsWith('line '));
  check(
      lines.length === 10000 && lines.every((line, i) => line === `line ${i}`),
      `chatty wrote ${lines.length} lines, the last one is ${lines.at(-1)}`);
  await choose(page, 'slow');
  await page.waitForFunction(
      () => !document.querySelector('#compile').disabled, {timeout: 30000});
  await page.click('#compile');
  await page.waitForFunction(
      () => document.querySelector('#compile').classList.contains('cancel'),
      {timeout: 10000});
  await new Promise(done => setTimeout(done, 2000));
  await page.click('#compile');
  await page.waitForFunction(
      () => document.querySelector('#console-log')
                .textContent.includes('Run canceled'),
      {timeout: 10000});
  await choose(page, 'legacy');
  check(await run(page) === 'done', 'nothing ran after cancel');

  // Only the script that made a model saves it, under its own name.
  const saveBoth = async () => {
    const glb = await page.evaluate(() => {
      const before = window.downloads.length;
      document.querySelector('#glb').click();
      return window.downloads.slice(before);
    });
    return [...glb, ...await saveThreeMF(page)];
  };
  await choose(page, 'Intro');
  const unrun = await saveBoth();
  check(
      unrun.length === 0,
      `Intro saved before it ran: ${JSON.stringify(unrun)}`);
  check(await run(page) === 'done', 'Intro did not run');
  await page.waitForFunction(
      () => !document.querySelector('#threemf').disabled, {timeout: 30000});
  // A run makes no 3MF. Save 3MF asks for one, once, shows that it is being
  // made, and saves it when it comes.
  const made3MF = async () =>
      (await consoleText(page)).split('Exporting 3MF').length - 1;
  check(await made3MF() === 0, 'Intro made a 3MF before Save 3MF asked');
  const asking = await page.evaluate(() => {
    const button = document.querySelector('#threemf');
    const before = window.downloads.length;
    button.click();
    button.click();
    return {
      label: button.textContent,
      disabled: button.disabled,
      saved: window.downloads.length - before,
    };
  });
  check(
      asking.label === 'Exporting 3MF...' && asking.disabled &&
          asking.saved === 0,
      `Save 3MF while it is made: ${JSON.stringify(asking)}`);
  await page.waitForFunction(
      () => document.querySelector('#threemf').textContent === 'Save 3MF' &&
          !document.querySelector('#threemf').disabled,
      {timeout: 30000});
  const asked = await page.evaluate(async () => {
    const {name, href} = window.downloads.at(-1);
    const bytes = new Uint8Array(await (await fetch(href)).arrayBuffer());
    return {name, href, magic: String.fromCharCode(...bytes.slice(0, 2))};
  });
  check(
      asked.name === 'Intro.3mf' && asked.magic === 'PK' &&
          await made3MF() === 1,
      `Save 3MF saved ${JSON.stringify(asked)}, made ${await made3MF()}`);
  // Saving again takes the same file.
  const ran = await saveBoth();
  check(
      ran[1]?.href === asked.href && await made3MF() === 1,
      `Save 3MF again made another: ${JSON.stringify(ran)}`);
  check(
      ran.map(({name}) => name).join() === 'Intro.glb,Intro.3mf' &&
          ran[0].href === await viewerSrc(page),
      `Intro saved ${JSON.stringify(ran)}`);
  // A run that ends after a switch leaves the new script unsaved and ready
  // to run.
  await choose(page, 'brief');
  await page.waitForFunction(
      () => !document.querySelector('#compile').disabled, {timeout: 30000});
  await page.click('#compile');
  await page.waitForFunction(
      () => document.querySelector('#compile').classList.contains('cancel'),
      {timeout: 10000});
  await choose(page, 'Intro');
  await page.waitForFunction(
      () => !document.querySelector('#compile').classList.contains('cancel'),
      {timeout: 30000});
  await new Promise(done => setTimeout(done, 1000));
  const switched = await saveBoth();
  check(
      switched.length === 0,
      `brief saved as ${JSON.stringify(switched.map(({name}) => name))}`);
  check(
      !await page.$eval('#compile', button => button.disabled),
      'Intro cannot run after brief ended');
  // Files that come after the next run starts are not its model. Intro's
  // run ends, and before its files come, brief opens and runs.
  await page.evaluate(() => {
    const button = document.querySelector('#compile');
    new MutationObserver((_, observer) => {
      if (button.classList.contains('cancel')) return;
      observer.disconnect();
      [...document.querySelectorAll('#fileDropdown button.item')]
          .find(item => item.textContent.trim() === 'brief')
          .click();
      button.click();
      window.revoked = [];
      const revoke = URL.revokeObjectURL;
      URL.revokeObjectURL = url => {
        window.revoked.push(url);
        revoke.call(URL, url);
      };
    }).observe(button, {attributes: true, attributeFilter: ['class']});
    button.click();
  });
  // Intro's GLB comes after brief starts: dropped, or taken for brief's.
  await page.waitForFunction(
      () => window.revoked?.length >= 1 ||
          !document.querySelector('#glb').disabled,
      {timeout: 30000});
  const late = await saveBoth();
  check(
      late.length === 0,
      `Intro saved as ${JSON.stringify(late.map(({name}) => name))}`);
  await page.click('#compile');
  await page.waitForFunction(
      () => document.querySelector('#console-log')
                .textContent.includes('Run canceled'),
      {timeout: 10000});

  // A model run again needs a new 3MF. One asked for and then left for
  // another script is not saved.
  await choose(page, 'legacy');
  check(await run(page) === 'done', 'legacy did not run');
  await page.waitForFunction(
      () => !document.querySelector('#threemf').disabled, {timeout: 30000});
  const legacy3MF = await saveThreeMF(page);
  check(
      legacy3MF.map(({name}) => name).join() === 'legacy.3mf',
      `legacy saved ${JSON.stringify(legacy3MF)}`);
  const edit = code => page.evaluate(code => {
    window.monaco.editor.getEditors()[0].setValue(code);
  }, code);
  // A cancel takes the worker that holds the model, so nothing is left to
  // save.
  await edit(scripts.brief);
  await page.click('#compile');
  await page.waitForFunction(
      () => document.querySelector('#compile').classList.contains('cancel'),
      {timeout: 10000});
  await page.click('#compile');
  check(
      await page.$eval(
          '#save',
          save => save.querySelector('#glb').disabled &&
              save.querySelector('#threemf').disabled),
      'legacy can be saved after its worker was stopped');
  await edit(scripts.legacy);
  check(await run(page) === 'done', 'legacy did not run again');
  await page.waitForFunction(
      () => !document.querySelector('#threemf').disabled, {timeout: 30000});
  // The next 3MF asked for fails, as the worker would say.
  const fail3MF = () => page.evaluate(() => {
    const post = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function(message, ...rest) {
      if (message?.type !== 'export' || message.extension !== '3mf') {
        return post.call(this, message, ...rest);
      }
      Worker.prototype.postMessage = post;
      setTimeout(() => this.onmessage({
        target: this,
        data: {type: 'error', name: 'Error', message: 'no 3MF today'},
      }));
    };
  });
  // A 3MF that fails after a run starts is the 3MF's failure, not the run's.
  await fail3MF();
  const beforeRun = await viewerSrc(page);
  await page.evaluate(code => {
    document.querySelector('#threemf').click();
    window.monaco.editor.getEditors()[0].setValue(code);
    document.querySelector('#compile').click();
  }, scripts.legacy + '\n');
  check(
      await settle(page, beforeRun) === 'done' &&
          (await consoleText(page))
              .includes('Save 3MF failed: Error: no 3MF today'),
      'a 3MF that failed during a run stopped the run');
  await page.waitForFunction(
      () => !document.querySelector('#threemf').disabled, {timeout: 30000});
  const left = await page.evaluate(async () => {
    const glb = document.querySelector('#viewer').src;
    const before = window.downloads.length;
    window.revoked = [];
    const button = document.querySelector('#threemf');
    button.click();
    const label = button.textContent;
    [...document.querySelectorAll('#fileDropdown button.item')]
        .find(item => item.textContent.trim() === 'Intro')
        .click();
    // Leaving revokes the GLB, and the 3MF when it comes.
    const end = Date.now() + 30000;
    while (!window.revoked.some(url => url !== glb) && Date.now() < end) {
      await new Promise(done => setTimeout(done, 50));
    }
    return {
      label,
      revoked: window.revoked.length,
      saved: window.downloads.slice(before),
      after: button.textContent,
    };
  });
  check(
      left.label === 'Exporting 3MF...' && left.revoked === 2 &&
          left.saved.length === 0 && left.after === 'Save 3MF',
      `a 3MF asked for and left: ${JSON.stringify(left)}`);

  // A 3MF that fails is said so, and leaves the model to save or try again.
  check(await run(page) === 'done', 'Intro did not run after legacy');
  await page.waitForFunction(
      () => !document.querySelector('#threemf').disabled, {timeout: 30000});
  const model = await viewerSrc(page);
  await fail3MF();
  const failed = await saveThreeMF(page);
  check(
      failed.length === 0 &&
          (await consoleText(page))
              .includes('Save 3MF failed: Error: no 3MF today') &&
          await viewerSrc(page) === model &&
          await page.$eval('#poster', poster => poster.textContent) !==
              'Error' &&
          await page.$eval(
              '#save',
              save => !save.querySelector('#glb').disabled &&
                  !save.querySelector('#threemf').disabled),
      `after a failed 3MF: ${JSON.stringify(failed)}`);
  const retried = await saveThreeMF(page);
  check(
      retried.map(({name}) => name).join() === 'Intro.3mf',
      `Save 3MF after a failure saved ${JSON.stringify(retried)}`);

  // Cancel before the first model loads, then with an animation in view.
  await open(
      page,
      site + '#v=alpha&' + encodeURIComponent('preview<code>' + scripts.slow));
  await waitForEditor(page);
  await page.click('#compile.cancel');
  check(!await runDisabled(), 'canceling the first run disabled Run');
  check(
      await page.$eval('#poster', poster => poster.textContent) ===
          'Run canceled',
      'the first run still looks in progress after cancel');

  const showAnimation = async () => {
    await edit(`import {GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';
const node = new GLTFNode();
node.manifold = Manifold.cube([10, 6, 3], true);
node.rotation = t => [0, 0, 360 * t];
export default node;`);
    check(await run(page) === 'done', 'the animation did not run');
    await page.waitForSelector('#play.pause', {visible: true});
    await page.click('#play');
    await page.waitForSelector('#scrubber', {visible: true});
  };
  await showAnimation();
  const animated = await viewerSrc(page);
  const animationTime = () =>
      page.$eval('#viewer', viewer => viewer.currentTime);
  await page.click('#scrubber');
  const pausedTime = await animationTime();
  check(pausedTime > 0, 'the scrubber did not move the animation');
  await page.click('#theme');
  check(
      await viewerSrc(page) === animated &&
          await animationTime() === pausedTime &&
          await page.$eval('#viewer', viewer => viewer.paused),
      'switching theme disturbed the paused animation');
  await page.click('#theme');
  await edit(scripts.slow);
  await page.click('#compile');
  await page.click('#compile.cancel');
  check(
      await viewerSrc(page) === animated &&
          await page.$eval('#viewer', viewer => viewer.modelIsVisible) &&
          await page.$eval('#scrubber', slider => slider.checkVisibility()) &&
          await page.$eval('#glb', button => button.disabled),
      'cancel should leave the animation visible but not saveable');
  check(!await runDisabled(), 'canceling with a model in view disabled Run');

  // Errors cover the model and its controls until another animation loads.
  const errors = [
    ['', 'No output as no model was exported'],
    [scripts.bad, 'deliberate model error'],
  ];
  for (const [code, message] of errors) {
    await edit(code);
    check(
        await run(page) === 'error' &&
            (await consoleText(page)).includes(message),
        `expected ${message}`);
    check(
        !await page.$eval('#viewer', viewer => viewer.modelIsVisible) &&
            !await page.$eval('#animation', bar => bar.checkVisibility()),
        `model or animation controls still visible after ${message}`);
    await showAnimation();
  }

  // A v= link runs on its runtime in place, and is saved with it.
  await open(
      page,
      site + '#v=alpha&' + encodeURIComponent('linked<code>' + scripts.good));
  await waitForEditor(page);
  check(await settle(page, '') === 'done', 'the alpha link did not run');
  check(
      await runtimeOf(page) === 'alpha' && await current(page) === 'linked' &&
          (await storedRuntimes(page))?.linked === 'alpha',
      `the alpha link opened ${await current(page)} on ${
          await runtimeOf(page)}`);

  // A link pasted into this tab opens too, and saves the edits it leaves. Back
  // returns to the script before it, and Forward does not add a second copy.
  await page.evaluate(() => {
    const [editor] = window.monaco.editor.getEditors();
    editor.executeEdits(
        'test',
        [{range: new window.monaco.Range(1, 1, 1, 1), text: '// edited\n'}]);
  });
  const waitForScript = name => page.waitForFunction(
      name => document.querySelector('#current').textContent === name &&
          !document.querySelector('#version').disabled,
      {timeout: 60000}, name);
  await page.goto(
      site + '#v=3&' + encodeURIComponent('pasted<code>' + scripts.legacy));
  await waitForScript('pasted');
  check(
      await settle(page, '') === 'done' && await runtimeOf(page) === '3' &&
          await editorCode(page) === scripts.legacy,
      `the pasted link opened ${await editorCode(page)} on ${
          await runtimeOf(page)}`);
  await page.goBack({waitUntil: 'domcontentloaded'});
  await waitForScript('linked');
  check(
      await settle(page, '') === 'done' && await runtimeOf(page) === 'alpha' &&
          await editorCode(page) === '// edited\n' + scripts.good,
      `Back from the pasted link opened ${await editorCode(page)}`);
  await page.goForward({waitUntil: 'domcontentloaded'});
  await waitForScript('pasted');
  check(
      await page.evaluate(
          () => localStorage.getItem('ManifoldCADpasted 1') === null),
      'Forward saved the pasted link again');

  // A script is shared with the scripts and examples it reaches, by the names
  // they have here.
  const save = (saved, version = 'alpha') => page.evaluate((saved, version) => {
    for (const [name, code] of Object.entries(saved)) {
      localStorage.setItem('ManifoldCAD' + name, code);
      localStorage.setItem('manifoldcad-runtime:' + name, version);
    }
  }, saved, version);
  const parts = {
    shaft: `import {Manifold} from 'manifold-3d/manifoldCAD';
import {size} from './lib/part';
// import './unused';
console.log(\`size \${size}\`);
export default Manifold.cube(size);
`,
    'lib/part': `import {spurGear} from './involute-gear-library';
import {size as length} from './size';
export const size = spurGear ? length : 7;
`,
    size: 'export const size = 12;\n',
  };
  await save({...parts, unused: ''});
  await open(page, site + '#v=alpha&shaft');
  await waitForEditor(page);
  check(await settle(page, '') === 'done', 'shaft did not run');
  await page.click('#share');
  await page.waitForFunction(() => window.copied.length === 2);
  const [workspaceLink] = await page.evaluate(() => window.copied);
  const workspaceStart = site + '#v=alpha&' + encodeURIComponent('<workspace>');
  check(
      workspaceLink.startsWith(workspaceStart),
      `Share of shaft wrote ${workspaceLink}`);
  const workspace = JSON.parse(
      decodeURIComponent(workspaceLink.slice(workspaceStart.length)));
  const {'involute-gear-library': library, ...own} = workspace.files;
  check(
      workspace.entry === 'shaft' && library?.includes('spurGear') &&
          JSON.stringify(Object.entries(own).sort()) ===
              JSON.stringify(Object.entries(parts).sort()),
      `shaft was shared as ${JSON.stringify(workspace)}`);

  // Its link opens those files as they were, neither using nor changing the
  // saved scripts, whatever their names.
  await save({
    size: 'export const size = 20;\n',
    'lib/size': 'export const size = 36;\n',
    'involute-gear-library': 'export const spurGear = null;\n',
  });
  const savedScripts = () => page.evaluate(
      () => JSON.stringify(
          Object.entries(localStorage)
              .filter(([key]) => /^ManifoldCAD|^manifoldcad-r/.test(key))
              .sort()));
  const scriptsBefore = await savedScripts();
  const opensWorkspace = async () => await settle(page, '') === 'done' &&
      await current(page) === 'shaft 1' &&
      (await consoleText(page)).includes('size 12');
  await open(page, workspaceLink);
  await waitForEditor(page);
  check(
      await opensWorkspace(),
      `the workspace opened ${await current(page)}: ${
          await consoleText(page)}`);
  await choose(page, 'shaft 1/lib/part');
  await choose(page, 'shaft 1/size');
  check(
      await editorCode(page) === parts.size, 'the workspace has another size');
  check(
      page.url() === workspaceLink,
      `a file of the workspace has the address ${page.url()}`);
  await page.reload({waitUntil: 'domcontentloaded'});
  await waitForEditor(page);
  check(await opensWorkspace(), 'the workspace did not survive a reload');
  check(
      await savedScripts() === scriptsBefore,
      `the workspace changed the saved scripts to ${await savedScripts()}`);

  // Editing one of its files makes a normal script, which it does not use.
  await choose(page, 'shaft 1/size');
  await edit('export const size = 15;\n');
  const copyName = await current(page);
  check(
      copyName.startsWith('New Script') &&
          await page.evaluate(
              name => localStorage.getItem('ManifoldCAD' + name), copyName) ===
              'export const size = 15;\n',
      `an edit in the workspace went to ${copyName}`);
  await choose(page, 'shaft 1');
  check(
      await run(page) === 'done' &&
          (await consoleText(page)).includes('size 12'),
      'the edit changed the workspace');

  // Undo in the copy brings back the code, but not the workspace's scripts.
  await edit(parts.shaft + '\n');
  await page.click('#undo');
  check(
      await current(page) !== 'shaft 1' &&
          await editorCode(page) === parts.shaft && !await runDisabled(),
      'Run was disabled for a copy of a workspace script');
  check(
      await run(page) === 'done' &&
          (await consoleText(page)).includes('size 7'),
      `the copy said ${await consoleText(page)}`);

  // Running out of storage partway through Import leaves no partial copies.
  await choose(page, 'shaft 1/size');
  const fileAction = () => page.$$eval(
      '#file-margin > .icon', buttons =>
          buttons.filter(b => b.offsetWidth).map(b => b.id).join(','));
  check(
      await fileAction() === 'import',
      'Expected only Import on a shared helper');
  const beforeImport = await savedScripts();
  await page.evaluate(() => {
    const set = Storage.prototype.setItem;
    try {
      Storage.prototype.setItem = function(key, value) {
        if (key.startsWith('manifoldcad-runtime:')) {
          throw new DOMException('Storage full', 'QuotaExceededError');
        }
        set.call(this, key, value);
      };
      document.querySelector('#import').click();
    } finally {
      Storage.prototype.setItem = set;
    }
  });
  check(
      await savedScripts() === beforeImport &&
          await current(page) === 'shaft 1/size' &&
          (await consoleText(page)).includes('Storage full'),
      'a failed Import changed the saved scripts or closed the workspace');

  // Import from a helper. The editable entry and its nested imports keep
  // their own versions of size and the gear library, even after a reload.
  await page.click('#import');
  const imported = await current(page);
  check(
      imported === 'shaft 2' &&
          (await storedRuntimes(page))[imported] === 'alpha' &&
          await fileAction() === 'current-edit' &&
          (await editorCode(page)).includes(`// import './unused';`),
      `Import opened ${imported}`);
  await page.reload({waitUntil: 'domcontentloaded'});
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === imported &&
          (await consoleText(page)).includes('size 12'),
      `after Import, ${imported} said ${await consoleText(page)}`);

  await choose(page, 'size 1');
  await edit('export const size = 15;\n');
  await choose(page, imported);
  check(
      await run(page) === 'done' &&
          (await consoleText(page)).includes('size 15'),
      'the imported model did not pick up the edited helper');

  // The original script still uses its own helpers.
  await choose(page, 'shaft');
  check(
      await run(page) === 'done' &&
          (await consoleText(page)).includes('size 7'),
      `after the workspace, shaft said ${await consoleText(page)}`);

  // A workspace link that is cut short opens nothing.
  await open(page, workspaceLink.slice(0, -20));
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === 'shaft',
      `a cut workspace link opened ${await current(page)}`);

  // Share follows a require() too. It can't follow a path that is put together,
  // so it shares no script for one. The link still doesn't use the scripts of
  // whoever opens it.
  const sizedBy = path => `import {Manifold} from 'manifold-cad/manifoldCAD';
const {size} = ${path};
console.log(\`size \${size}\`);
export default Manifold.cube(size);
`;
  const requiring = {
    whole: sizedBy(`require('./gear')`),
    joined:
        sizedBy(`require('./gear' + '-v2')`) + `import('./gear' + '-v2');\n`,
    gear: 'export const size = 12;\n',
    'gear-v2': 'export const size = 15;\n',
  };
  const links = {};
  for (const [name, files, size] of [
           ['whole', ['gear', 'whole'], 12], ['joined', ['joined'], 15]]) {
    await save(requiring, '4');
    await open(page, site + '#v=4&' + name);
    await waitForEditor(page);
    check(
        await settle(page, '') === 'done' &&
            (await consoleText(page)).includes(`size ${size}`),
        `${name} said ${await consoleText(page)}`);
    await page.click('#share');
    await page.waitForFunction(() => window.copied.length > 0);
    links[name] = await page.evaluate(() => window.copied[0]);
    const text = decodeURIComponent(links[name].split('&')[1]);
    check(
        text.startsWith('<workspace>') &&
            JSON.stringify(
                Object.keys(JSON.parse(text.slice(11)).files).sort()) ===
                JSON.stringify(files),
        `${name} was shared as ${text}`);
  }
  await save(
      {
        gear: 'export const size = 36;\n',
        'gear-v2': 'export const size = 37;\n'
      },
      '4');
  for (const [name, result, said] of [
           ['whole', 'done', 'size 12'], ['joined', 'error', null]]) {
    await open(page, links[name]);
    await waitForEditor(page);
    const ended = await settle(page, '');
    const size = (await consoleText(page)).match(/size \d+/)?.[0] ?? null;
    check(
        ended === result && size === said,
        `the link of ${name} ended in ${ended} and ${size}`);
  }
  // The last link has a computed path. Import cannot safely rewrite it.
  const beforeJoined = await savedScripts();
  await page.click('#import');
  check(
      await savedScripts() === beforeJoined &&
          (await consoleText(page)).includes('Could not import workspace'),
      'Import used a local script for a computed path');
  await page.evaluate(
      names => {
        for (const name of names) {
          localStorage.removeItem('ManifoldCAD' + name);
          localStorage.removeItem('manifoldcad-runtime:' + name);
        }
      },
      [
        ...Object.keys(parts), 'unused', 'lib/size', 'involute-gear-library',
        ...Object.keys(requiring)
      ]);

  // A new parts/gear would hide the top-level gear from parts/pin, even
  // though there is no saved script called parts/gear.
  await save(
      {
        pin: sizedBy(`require('./parts/pin')`),
        'parts/pin': `export {size} from './gear';`,
        gear: 'export const size = 36;',
      },
      '4');
  const pin = {
    entry: 'pin',
    files: {
      pin: sizedBy(`require('./parts/gear')`),
      'parts/gear': requiring.gear
    },
  };
  await open(
      page,
      site + '#v=4&' + encodeURIComponent('<workspace>' + JSON.stringify(pin)));
  await waitForEditor(page);
  check(await settle(page, '') === 'done', 'the shared pin failed to run');
  await page.click('#import');
  check(
      await run(page) === 'done' &&
          (await consoleText(page)).includes('size 12'),
      'the imported pin lost its gear');
  await choose(page, 'pin');
  check(
      await run(page) === 'done' &&
          (await consoleText(page)).includes('size 36'),
      'Import changed the gear used by the saved pin');

  // A link without a version runs on v3, and the console offers the versioned
  // link under the version, once, while the script is open on v3.
  const oldPayload = encodeURIComponent('old link<code>' + scripts.legacy);
  await open(page, site + '#' + oldPayload);
  await waitForEditor(page);
  check(await settle(page, '') === 'done', 'the old link did not run');
  check(await runtimeOf(page) === '3', 'the old link is not on v3');
  const versionedLinks = () => page.$$eval(
      '#console-notes .link',
      links => JSON.stringify(links.map(link => link.textContent)));
  const expectedLinks = JSON.stringify([site + '#v=3&' + oldPayload]);
  const offersLinkOnce = async () =>
      (await consoleNotes(page)).split('does not say which').length === 2 &&
      await versionedLinks() === expectedLinks &&
      !(await consoleText(page)).includes('does not say which');
  check(
      await offersLinkOnce(),
      `the console does not offer the v=3 link: ${await consoleNotes(page)}`);
  // A run clears the log, not the line.
  await choose(page, 'legacy');
  await choose(page, 'old link');
  check(await run(page) === 'done', 'the old link did not run again');
  check(
      await offersLinkOnce(),
      `the v=3 link did not stay once through a run: ${
          await consoleNotes(page)}`);
  check(await pick(page, 'alpha') === 'done', 'old link did not run on alpha');
  check(
      !(await consoleNotes(page)).includes('does not say which'),
      'the v=3 link stayed on alpha');
  check(await pick(page, '3') === 'done', 'old link did not run on v3 again');
  check(
      await versionedLinks() === expectedLinks,
      'the v=3 link did not come back on v3');
  await choose(page, 'legacy');
  check(
      !(await consoleNotes(page)).includes('does not say which'),
      'the v=3 link stayed for another script');

  // A version this editor does not have is named, not saved and not run.
  await open(
      page, site + '#v=9&' + encodeURIComponent('nine<code>' + scripts.good));
  await page.waitForFunction(
      () => document.querySelector('#poster').textContent.includes(
          '"9", which is not available here'),
      {timeout: 30000});
  await new Promise(done => setTimeout(done, 2000));
  check(
      await page.evaluate(() => localStorage.getItem('ManifoldCADnine')) ===
              null &&
          !await viewerSrc(page),
      'the v=9 link was saved or run');
  // Correcting the version in the address opens the link.
  await page.goto(
      site + '#v=3&' + encodeURIComponent('nine<code>' + scripts.good));
  await waitForScript('nine');
  check(
      await settle(page, '') === 'done' && await runtimeOf(page) === '3',
      `the corrected link opened ${await current(page)} on ${
          await runtimeOf(page)}`);

  // The old alpha/ address forwards its links to alpha here.
  await open(
      page,
      site + 'alpha/#' + encodeURIComponent('from alpha<code>' + scripts.good));
  await waitForEditor(page);
  check(page.url().startsWith(site + '#'), `alpha/ went to ${page.url()}`);
  check(await settle(page, '') === 'done', 'the alpha/ link did not run');
  check(
      await runtimeOf(page) === 'alpha' && await current(page) === 'from alpha',
      'the alpha/ link is not on alpha');

  // A link to an example names its runtime too, and so does an old alpha/
  // bookmark.
  await chooseOn(page, 'legacy', '3');
  await open(page, site + 'alpha/#Intro');
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === 'Intro' &&
          await runtimeOf(page) === 'alpha',
      `alpha/#Intro opened ${await current(page)} on ${await runtimeOf(page)}`);
  await open(page, site + 'alpha/#unrecorded');
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' &&
          await current(page) === 'unrecorded' &&
          await runtimeOf(page) === 'alpha' &&
          (await storedRuntimes(page))?.unrecorded === 'alpha',
      `alpha/#unrecorded opened ${await current(page)} on ${
          await runtimeOf(page)}`);
  // A bare alpha/ opens the last script there too, if it has no record.
  await page.evaluate(
      () => localStorage.setItem('ManifoldCADcurrentName', 'bare'));
  await open(page, site + 'alpha/');
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === 'bare' &&
          await runtimeOf(page) === 'alpha',
      `bare alpha/ opened ${await current(page)} on ${await runtimeOf(page)}`);
  // A link with no version opens an example on v3, and the address then
  // names the runtime.
  await open(page, site + '#Intro');
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === 'Intro' &&
          await runtimeOf(page) === '3',
      `#Intro opened ${await current(page)} on ${await runtimeOf(page)}`);
  check(page.url() === site + '#v=3&Intro', `#Intro became ${page.url()}`);
  await chooseOn(page, 'good', 'alpha');
  await open(page, site + '#v=3&Intro');
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === 'Intro' &&
          await runtimeOf(page) === '3',
      `#v=3&Intro opened ${await current(page)} on ${await runtimeOf(page)}`);
  await open(page, site + '#v=alpha');
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await runtimeOf(page) === 'alpha' &&
          await page.evaluate(
              () => localStorage.getItem('ManifoldCADv=alpha')) === null,
      `#v=alpha opened ${await current(page)} on ${await runtimeOf(page)}`);
  // A version alone leaves a saved script on its own runtime.
  await chooseOn(page, 'legacy', '3');
  await open(page, site + '#v=alpha&');
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === 'legacy' &&
          await runtimeOf(page) === '3' &&
          (await storedRuntimes(page))?.legacy === '3',
      `#v=alpha& moved legacy to ${await runtimeOf(page)}`);
  // With storage too full for the last runtime and current name, opening a
  // script on another runtime still switches whole.
  await page.evaluate(() => {
    const setItem = Storage.prototype.setItem;
    Storage.prototype.setItem = function(key, value) {
      if (key === 'manifoldcad-last-runtime' ||
          key === 'ManifoldCADcurrentName') {
        throw new DOMException('full', 'QuotaExceededError');
      }
      return setItem.call(this, key, value);
    };
  });
  check(
      await chooseOn(page, 'good', 'alpha') === 'done' &&
          await current(page) === 'good',
      `with full storage good opened ${await current(page)} on ${
          await runtimeOf(page)}`);

  // The page Chrome opens for a web+manifoldcad: link, per the manifest.
  const handler =
      (await (await page.createCDPSession()).send('Page.getAppManifest'))
          .manifest.protocolHandlers.find(
              ({protocol}) => protocol === 'web+manifoldcad');

  // Offline, every runtime used online still runs.
  await open(page, site);
  await waitForEditor(page);
  await settle(page, '');
  server.setOffline('stall');
  try {
    await page.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  } catch {
    throw new Error('offline reload did not complete');
  }
  await waitForEditor(page);
  check(await runtimeOf(page) === '3', 'offline reload left v3');
  check(await settle(page, '') === 'done', 'offline reload did not run');
  check(
      await chooseOn(page, 'good', 'alpha') === 'done',
      'offline good did not run on alpha');
  check(
      await chooseOn(page, 'bad', '3') === 'error',
      'offline bad model did not fail on v3');
  check(
      await chooseOn(page, 'good', 'alpha') === 'done',
      'offline run after an error failed');
  check(
      await chooseOn(page, 'legacy', '3') === 'done',
      'offline legacy did not run on v3');

  // Chrome escapes the link like encodeURIComponent into the handler's %s.
  const link = 'web+manifoldcad:v=alpha&' +
      encodeURIComponent('opened<code>' + scripts.good);
  try {
    await open(page, handler.url.replace('%s', encodeURIComponent(link)));
  } catch {
    throw new Error('offline web+manifoldcad: link did not load');
  }
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await current(page) === 'opened' &&
          await runtimeOf(page) === 'alpha',
      'the offline web+manifoldcad: link did not run on alpha');

  // A compressed link opens offline on its runtime. One that fails its
  // checksum opens like any unreadable link, without saving a script.
  await open(page, shared);
  await waitForEditor(page);
  check(
      await settle(page, '') === 'done' && await runtimeOf(page) === '3' &&
          await editorCode(page) === scripts.legacy,
      'the compressed link did not reproduce its script and runtime offline');
  const damaged = deflateSync('damaged<code>' + scripts.good);
  damaged[damaged.length - 1] ^= 1;
  await open(page, `${site}#v=4&z=${damaged.toString('base64url')}`);
  await waitForEditor(page);
  check(
      await current(page) !== 'damaged' &&
          await page.evaluate(
              () => localStorage.getItem('ManifoldCADdamaged') === null),
      'a damaged compressed link opened a script');

  // A script whose name looks like a protocol link reloads as itself.
  await choose(page, 'open=foo');
  await page.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  await page.waitForFunction(
      () => document.querySelector('#current').textContent === 'open=foo',
      {timeout: 30000});
  server.setOffline(false);

  // A script saved before records opens on v3, which is not remembered.
  const oldContext = await browser.createBrowserContext();
  const oldVisitor = await newPage(oldContext);
  await firstVisit(oldVisitor);
  await oldVisitor.evaluate(source => {
    localStorage.setItem('ManifoldCADold', source);
    localStorage.setItem('ManifoldCADcurrentName', 'old');
  }, scripts.good);
  await open(oldVisitor, site);
  await waitForEditor(oldVisitor);
  check(
      await current(oldVisitor) === 'old' &&
          await runtimeOf(oldVisitor) === '3' &&
          await oldVisitor.evaluate(
              () => localStorage.getItem('manifoldcad-last-runtime')) === null,
      `an old script opened on ${await runtimeOf(oldVisitor)} and left ${
          await oldVisitor.evaluate(
              () => localStorage.getItem('manifoldcad-last-runtime'))}`);
  await oldContext.close();

  // Where the editor needs a script and has none to open, it opens the
  // runtime's first example, whatever its name. First, a first visit.
  server.renameMenus(true);
  const firstContext = await browser.createBrowserContext();
  const firstVisitor = await newPage(firstContext);
  await firstVisit(firstVisitor);
  check(
      await current(firstVisitor) === firstExampleOf(newest) &&
          await settle(firstVisitor, '') === 'done',
      `with renamed menus, a first visit opened ${
          await current(firstVisitor)}`);
  // A switch to a runtime without the open example.
  check(
      await pick(firstVisitor, '3') === 'done' &&
          await current(firstVisitor) === firstExampleOf('3'),
      `the switch to v3 opened ${await current(firstVisitor)}`);
  // Deleting the open script.
  await choose(firstVisitor, 'legacy');
  const clickTrash = () => firstVisitor.evaluate(
      () => [...document.querySelectorAll('#fileDropdown .item')]
                .find(item => item.querySelector('span')?.textContent ===
                          'legacy')
                .querySelector('.trash')
                .click());
  await clickTrash();
  // A second click more than half a second later deletes.
  await new Promise(done => setTimeout(done, 700));
  await clickTrash();
  check(
      await current(firstVisitor) === firstExampleOf('3'),
      `deleting legacy opened ${await current(firstVisitor)}`);
  // A name the fallback runtime does not have, while the runtime named
  // cannot load.
  server.setOffline('drop');
  await open(firstVisitor, site + '#v=alpha&NoSuchName');
  await waitForEditor(firstVisitor);
  check(
      await runtimeOf(firstVisitor) === '3' &&
          await current(firstVisitor) === firstExampleOf('3'),
      `#v=alpha&NoSuchName with alpha offline opened ${
          await current(firstVisitor)} on ${await runtimeOf(firstVisitor)}`);
  server.setOffline(false);
  await firstContext.close();
  server.renameMenus(false);

  // A reload while a run still loads its files is not the script's fault, so
  // the script runs again. One that uses another script needs esbuild.wasm.
  const slowContext = await browser.createBrowserContext();
  const slowVisitor = await newPage(slowContext);
  server.hold('esbuild.wasm');
  await open(
      slowVisitor,
      site + '?no-sw#v=alpha&' +
          encodeURIComponent(`waits<code>export {default} from './good';`));
  await slowVisitor.waitForSelector('#compile.cancel', {timeout: 30000});
  server.hold(null);
  await slowVisitor.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  await waitForEditor(slowVisitor);
  const poster = () =>
      slowVisitor.$eval('#poster', poster => poster.textContent.trim());
  check(
      await poster() !== 'Auto-run disabled' &&
          await settle(slowVisitor, '') === 'done',
      `a reload while loading left "${await poster()}"`);
  // A script that already started and hangs does not run again.
  await open(
      slowVisitor,
      site + '?no-sw#v=alpha&' +
          encodeURIComponent('hangs<code>' + scripts.slow));
  await slowVisitor.waitForFunction(
      () => document.querySelector('#console-log')
                .textContent.includes('Bundling code took'),
      {timeout: 30000});
  await slowVisitor.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  await waitForEditor(slowVisitor);
  check(
      await poster() === 'Auto-run disabled',
      `a reload of a script that hangs left "${await poster()}"`);
  await slowContext.close();

  // Offline, a runtime never used says so and the editor stays put.
  const context = await browser.createBrowserContext();
  const visitor = await newPage(context);
  await firstVisit(visitor);
  check(await settle(visitor, '') === 'done', 'a new visitor ran nothing');
  const before = await runtimeOf(visitor);
  const other = before === 'alpha' ? '3' : 'alpha';
  server.setOffline('drop');
  await choosePicker(visitor, other);
  await visitor.waitForFunction(
      label => document.querySelector('#console-log')
                   .textContent.includes(`Could not load the ${label} runtime`),
      {timeout: 30000}, other === 'alpha' ? other : 'v' + other);
  check(
      await runtimeOf(visitor) === before &&
          await visitor.$eval('#version-current', l => l.textContent) ===
              (before === 'alpha' ? '\u03b1' : 'v' + before) &&
          await labelOf(visitor) === labels.get(before),
      'a failed switch changed the runtime');
  await choose(visitor, 'legacy');
  check(await run(visitor) === 'done', 'nothing ran after a failed switch');

  // A link for a runtime that cannot load opens on one that can, without
  // running, and keeps its own runtime.
  await open(
      visitor,
      site + `#v=${other}&` + encodeURIComponent('held<code>' + scripts.good));
  await waitForEditor(visitor);
  await visitor.waitForFunction(
      () => document.querySelector('#poster').textContent.includes('Auto-run'),
      {timeout: 30000});
  check(
      await current(visitor) === 'held' &&
          await runtimeOf(visitor) === before &&
          await labelOf(visitor) === labels.get(before),
      `held opened ${await current(visitor)} on ${await runtimeOf(visitor)}`);
  await choose(visitor, 'legacy');
  check(
      (await storedRuntimes(visitor))?.held === other,
      `held is stored as ${JSON.stringify(await storedRuntimes(visitor))}`);
  // The file list opens it the same way.
  await choose(visitor, 'held');
  await visitor.waitForFunction(
      () => document.querySelector('#console-log')
                .textContent.includes('held opens on'),
      {timeout: 30000});
  await choose(visitor, 'legacy');
  check(
      await runtimeOf(visitor) === before &&
          (await storedRuntimes(visitor))?.held === other,
      `reopened held is stored as ${
          JSON.stringify(await storedRuntimes(visitor))}`);
  // An example link keeps its address and is not remembered, so a reload
  // tries its runtime again.
  const lastRuntime = () =>
      visitor.evaluate(() => localStorage.getItem('manifoldcad-last-runtime'));
  const lastBefore = await lastRuntime();
  await open(visitor, site + `#v=${other}&Intro`);
  await waitForEditor(visitor);
  check(
      await runtimeOf(visitor) === before &&
          visitor.url() === site + `#v=${other}&Intro` &&
          await lastRuntime() === lastBefore,
      `a fallback for #v=${other}&Intro left ${visitor.url()}`);
  server.setOffline(false);
  await context.close();

  // Working scripts get no type errors: not for import.meta, and not for an
  // import of a script that loads after the one importing it.
  const checker = await newPage(browser.defaultBrowserContext());
  await open(checker, site);
  await checker.evaluate(() => {
    localStorage.setItem(
        'ManifoldCADa main',
        `import {size} from './z helper';\n` +
            `export default size + import.meta.url.length;\n`);
    localStorage.setItem('ManifoldCADz helper', 'export const size = 10;\n');
  });
  await open(checker, site);
  await waitForEditor(checker);
  await choose(checker, 'a main');
  await new Promise(done => setTimeout(done, 5000));
  const typeErrors = await checker.evaluate(
      () => monaco.editor.getModelMarkers({})
                .filter(
                    marker => marker.severity === monaco.MarkerSeverity.Error &&
                        /a main|z helper|Import Model|Gear Bearing/.test(
                            decodeURIComponent(marker.resource.path)))
                .map(marker => marker.message));
  check(
      typeErrors.length === 0,
      `working scripts have type errors: ${typeErrors}`);
  await checker.close();

  console.log('PASS runtimes, links, exports, cancel and offline use');
} catch (error) {
  console.log(pageLog.slice(-40).join('\n'));
  console.log(String(error));
  const pages = await browser.pages().catch(() => []);
  for (const page of pages) {
    console.log(
        page.url(),
        await page
            .evaluate(
                () => ({
                  run: document.querySelector('#compile')?.className,
                  disabled: document.querySelector('#compile')?.disabled,
                  poster: document.querySelector('#poster')?.textContent,
                  console: document.querySelector('#console-log')?.textContent,
                  docs: document.querySelector('#docs')?.href,
                }))
            .catch(() => null));
  }
  throw error;
} finally {
  await browser.close();
  await server.stop();
}
