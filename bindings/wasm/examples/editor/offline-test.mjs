// Browser regression test for the editor service worker's stalled-network
// fallback. The build is served below /alpha/ to match the deployed site.
import {existsSync} from 'node:fs';
import {readFile, stat} from 'node:fs/promises';
import {createServer} from 'node:http';
import {extname, relative, resolve} from 'node:path';
import puppeteer from 'puppeteer-core';

const host = 'manifoldcad.test';
const prefix = '/alpha/';
const dist = resolve('dist');
const chrome = process.env.CHROME_BIN ?? '/usr/bin/google-chrome';
const scripts = {
  good: `import {Manifold} from 'manifold-cad/manifoldCAD';
export default Manifold.cube(2);
`,
  bad: `import {Manifold} from 'manifold-cad/manifoldCAD';
throw new Error('deliberate model error');
export default Manifold.cube(1);
`,
  'open=foo': `import {Manifold} from 'manifold-cad/manifoldCAD';
export default Manifold.cube(3);
`,
};

if (!existsSync(chrome)) {
  if (process.env.CI) throw new Error(`Chrome not found at ${chrome}`);
  console.log(`offline test skipped: Chrome not found at ${chrome}`);
  process.exit(0);
}

function startServer() {
  const sockets = new Set();
  let offline = false;
  const server = createServer(async (request, response) => {
    if (offline) return;
    const url = new URL(request.url, 'http://unused');
    if (!url.pathname.startsWith(prefix)) {
      response.writeHead(404);
      response.end('not found');
      return;
    }
    const name = url.pathname.slice(prefix.length) || 'index.html';
    const file = resolve(dist, name);
    if (relative(dist, file).startsWith('..')) {
      response.writeHead(403);
      response.end();
      return;
    }
    try {
      const info = await stat(file);
      if (!info.isFile()) throw new Error('not a file');
      const body = await readFile(file);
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
      goOffline: () => {
        offline = true;
      },
      stop: () => new Promise(resolveStop => {
        for (const socket of sockets) socket.destroy();
        server.close(resolveStop);
      }),
    });
  }));
}

const contentTypes = {
  '.css': 'text/css',
  '.html': 'text/html',
  '.js': 'application/javascript',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
};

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

async function run(page) {
  await page.waitForFunction(
      () => !document.querySelector('#compile').disabled, {timeout: 60000});
  const before = await page.$eval('#viewer', viewer => viewer.src);
  await page.$eval('#poster', poster => poster.textContent = '');
  await page.click('#compile');
  const result = await page.waitForFunction(previous => {
    const button = document.querySelector('#compile');
    const poster = document.querySelector('#poster').textContent.trim();
    const viewer = document.querySelector('#viewer').src;
    if (!button.classList.contains('cancel') && poster === 'Error')
      return 'error';
    if (!button.classList.contains('cancel') && viewer && viewer !== previous)
      return 'done';
    return false;
  }, {timeout: 60000, polling: 100}, before);
  return result.jsonValue();
}

async function runOnline(page) {
  let error;
  for (let attempt = 0; attempt < 2; ++attempt) {
    try {
      if (await run(page) === 'done') return;
      error = new Error('online good model did not run');
    } catch (caught) {
      error = caught;
    }
  }
  throw error;
}

const server = await startServer();
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: [
    '--no-sandbox',
    `--host-resolver-rules=MAP ${host} 127.0.0.1`,
    `--unsafely-treat-insecure-origin-as-secure=${server.origin}`,
  ],
});

try {
  const page = await browser.newPage();
  await page.evaluateOnNewDocument(seed => {
    for (const [name, code] of Object.entries(seed)) {
      localStorage.setItem('ManifoldCAD' + name, code);
    }
    localStorage.setItem('ManifoldCADsafe', 'false');
  }, scripts);
  await page.goto(
      server.origin + prefix, {waitUntil: 'domcontentloaded', timeout: 30000});
  await page.waitForFunction(
      () => navigator.serviceWorker.controller &&
          !sessionStorage.getItem('manifoldcad-sw-controller-refresh'),
      {timeout: 30000});
  await page.reload({waitUntil: 'domcontentloaded', timeout: 30000});

  const cdp = await page.createCDPSession();
  const manifest = await cdp.send('Page.getAppManifest');
  const {installabilityErrors} = await cdp.send('Page.getInstallabilityErrors');
  if (manifest.errors.length || installabilityErrors.length) {
    throw new Error(`not installable: ${
        JSON.stringify([manifest.errors, installabilityErrors])}`);
  }
  // Each deployment path installs as its own app.
  if (manifest.manifest.id !== server.origin + prefix) {
    throw new Error(`app id ${manifest.manifest.id} is not this deployment`);
  }

  await choose(page, 'good');
  await runOnline(page);

  // A share link opened in a fresh page runs its model.
  await page.goto('about:blank');
  await page.goto(
      server.origin + prefix + '#' +
          encodeURIComponent('shared<code>' + scripts.good),
      {waitUntil: 'domcontentloaded', timeout: 30000});
  await page.waitForFunction(
      () => document.querySelector('#current').textContent === 'shared' &&
          document.querySelector('#viewer').src &&
          !document.querySelector('#compile').classList.contains('cancel'),
      {timeout: 60000});

  // The page Chrome opens for a web+manifoldcad: link, per the manifest.
  const handler =
      (await (await page.createCDPSession()).send('Page.getAppManifest'))
          .manifest.protocolHandlers.find(
              ({protocol}) => protocol === 'web+manifoldcad');

  server.goOffline();
  try {
    await page.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  } catch {
    throw new Error('offline reload did not complete');
  }
  await choose(page, 'good');
  if (await run(page) !== 'done')
    throw new Error('offline reload did not run a cached model');
  await choose(page, 'bad');
  if (await run(page) !== 'error')
    throw new Error('offline bad model did not report an error');
  await choose(page, 'good');
  if (await run(page) !== 'done') {
    throw new Error('offline model did not recover after a runtime error');
  }

  // Chrome escapes the link like encodeURIComponent into the handler's %s.
  const link =
      'web+manifoldcad:' + encodeURIComponent('opened<code>' + scripts.good);
  await page.goto('about:blank');
  try {
    await page.goto(
        handler.url.replace('%s', encodeURIComponent(link)),
        {waitUntil: 'domcontentloaded', timeout: 15000});
  } catch {
    throw new Error('offline web+manifoldcad: link did not load');
  }
  await page.waitForFunction(
      () => document.querySelector('#current').textContent === 'opened' &&
          document.querySelector('#viewer').src &&
          !document.querySelector('#compile').classList.contains('cancel'),
      {timeout: 60000});

  // A script whose name looks like a protocol link reloads as itself.
  await choose(page, 'open=foo');
  await page.reload({waitUntil: 'domcontentloaded', timeout: 15000});
  await page.waitForFunction(
      () => document.querySelector('#current').textContent === 'open=foo',
      {timeout: 30000});
  console.log(
      'PASS shared link, offline reload, run-after-error and web+manifoldcad: link');
} finally {
  await browser.close();
  await server.stop();
}
