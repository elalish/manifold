import {execFileSync} from 'node:child_process';
import {createHash, X509Certificate} from 'node:crypto';
import {appendFile, mkdir, mkdtemp, readFile, readdir, rm, writeFile} from 'node:fs/promises';
import {createSecureServer} from 'node:http2';
import {tmpdir} from 'node:os';
import {dirname, extname, join, relative} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {gzipSync} from 'node:zlib';
import puppeteer from 'puppeteer-core';

const [output, ...args] = process.argv.slice(2);
const repeats = Number(process.env.EDITOR_LOAD_REPEATS ?? 9);
if (!output || args.length || !Number.isInteger(repeats) || repeats < 1 || repeats % 2 !== 1) {
  throw new Error(
      'Usage: node benchmark-load.mjs OUTPUT.json (odd EDITOR_LOAD_REPEATS, default 9)');
}

const host = 'manifoldcad.test';
const timeout = 60000;
const chunkSize = 16 * 1024;
const wasmPadBytes = 100 * 1024;
const networks = {
  'Fast 4G': {bytes_per_second: 9e6 * 0.9 / 8, rtt_ms: 165},
  Broadband: {bytes_per_second: 6250000, rtt_ms: 20},
};
const visits = ['plain', 'shared-simple', 'shared-esbuild', 'repeat'];
const kinds = ['page', 'monaco', 'worker', 'wasm', 'data', 'other'];
const scripts = {
  'shared-simple': 'export default Manifold.cube(2);',
  'shared-esbuild': 'export default function make() { return Manifold.cube(2); }',
};
const contentTypes = {
  '.css': 'text/css; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.ts': 'video/mp2t',
  '.ttf': 'font/ttf',
  '.wasm': 'application/wasm',
};
const compress = new Set(['.css', '.glb', '.html', '.js', '.json', '.ttf', '.wasm']);
const now = () => performance.timeOrigin + performance.now();
const round = value => Math.round(value * 10) / 10;

function padWasm(raw) {
  const padding = Buffer.alloc(wasmPadBytes);
  let seed = 0x12345678;
  for (let i = 0; i < padding.length; i++) {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    padding[i] = seed & 255;
  }
  // Custom section ID, unsigned LEB128 length, and an empty section name.
  const section = [0];
  let length = padding.length + 1;
  while (length >= 128) {
    section.push((length & 127) | 128);
    length >>>= 7;
  }
  section.push(length, 0);
  return Buffer.concat([raw, Buffer.from(section), padding]);
}

function encodeFile(raw, extension, kind) {
  // Pages serves tiny CSS and JS files without gzip.
  const gzip = raw.length >= 256 && compress.has(extension);
  const body = gzip ? gzipSync(raw, {level: 9}) : raw;
  return {
    kind,
    body,
    headers: {
      'cache-control': 'max-age=600',
      'content-type': contentTypes[extension] ?? 'application/octet-stream',
      etag: '"' + createHash('sha256').update(body).digest('hex') + '"',
      ...(gzip ? {'content-encoding': 'gzip'} : {}),
    },
  };
}

async function loadFiles(root) {
  const files = new Map();
  for (const entry of await readdir(root, {withFileTypes: true, recursive: true})) {
    if (!entry.isFile() || entry.name.endsWith('.map')) continue;
    const file = join(entry.parentPath, entry.name);
    const path = '/' + relative(root, file);
    const extension = extname(file);
    let kind = 'other';
    if (extension === '.wasm') {
      kind = 'wasm';
    } else if (/^worker\.bundled(\b|-)/.test(entry.name)) {
      kind = 'worker';
    } else if (entry.name.endsWith('.d.ts') || entry.name === 'examples.json') {
      kind = 'data';
    } else if (/^(?:editor|ts)\.worker\b|^codicon\.ttf$/.test(entry.name) ||
               // Vite names the app stylesheet manifoldCAD.css and splits Monaco styles.
               (extension === '.css' && path.startsWith('/assets/') &&
                entry.name !== 'manifoldCAD.css')) {
      kind = 'monaco';
    } else if (extension === '.js' && path.startsWith('/assets/')) {
      const map = await readFile(file + '.map', 'utf8').catch(error => {
        if (error.code !== 'ENOENT') throw error;
        return '{"sources":[]}';
      });
      kind = JSON.parse(map).sources.some(source => source.includes('/monaco-editor')) ?
          'monaco' : 'page';
    } else if (['.html', '.css', '.glb'].includes(extension)) {
      kind = 'page';
    }
    const raw = await readFile(file);
    const asset = encodeFile(raw, extension, kind);
    if (path === '/assets/manifold.wasm' && wasmPadBytes) {
      asset.padded = encodeFile(padWasm(raw), extension, kind);
    }
    files.set(path, asset);
  }
  return files;
}

async function serve(files, network, scratch) {
  const keyPath = join(scratch, 'key.pem');
  const certPath = join(scratch, 'cert.pem');
  execFileSync('openssl', [
    'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
    '-keyout', keyPath, '-out', certPath, '-subj', `/CN=${host}`,
    '-addext', `subjectAltName=DNS:${host}`,
  ], {stdio: 'ignore'});
  const cert = await readFile(certPath);
  const spki = createHash('sha256')
                   .update(new X509Certificate(cert).publicKey.export({type: 'spki', format: 'der'}))
                   .digest('base64');
  const server = createSecureServer({cert, key: await readFile(keyPath)});
  let requests = [];
  let padded = false;
  server.on('stream', async (stream, headers) => {
    let {pathname: path} = new URL(headers[':path'], `https://${host}`);
    if (path.endsWith('/')) path += 'index.html';
    const asset = files.get(path);
    const file = (padded ? asset?.padded : undefined) ?? asset;
    const status = !file ? 404 :
        headers['if-none-match'] === file.headers.etag ? 304 : 200;
    const request = {
      path, kind: file?.kind ?? 'other', status: null, start: now(),
      first: null, end: null, bytes: 0, chunks: [], complete: false,
    };
    const bucket = stream.session.bucket ??= {next: 0};
    requests.push(request);
    stream.on('error', () => stream.close());
    stream.on('close', () => request.end ??= now());

    try {
      await delay(network.rtt_ms);
      if (stream.closed) return;
      stream.respond({
        ':status': status,
        ...(status === 200 ? {...file.headers, 'content-length': file.body.length} :
                             file ? {etag: file.headers.etag} : {}),
      });
      request.status = status;
      if (status === 200) {
        // Reserve downlink time on the session shared by all its streams.
        for (let offset = 0; offset < file.body.length; offset += chunkSize) {
          const chunk = file.body.subarray(offset, offset + chunkSize);
          const time = performance.now();
          // Allow catch-up between chunks, after pacing the first chunk.
          bucket.next = Math.max(bucket.next, time - (offset === 0 ? 0 : 16)) +
              1000 * chunk.length / network.bytes_per_second;
          if (bucket.next > time) await delay(bucket.next - time);
          if (stream.closed) return;
          request.first ??= now();
          await new Promise((accept, reject) => {
            stream.write(chunk, error => error ? reject(error) : accept());
          });
          request.bytes += chunk.length;
          request.chunks.push([now(), chunk.length]);
        }
      }
      await new Promise(accept => stream.end(accept));
      request.complete = !stream.aborted;
    } catch (error) {
      if (!stream.closed && !stream.destroyed) stream.destroy(error);
    } finally {
      request.end ??= now();
    }
  });

  await new Promise((accept, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', accept);
  });
  return {
    origin: `https://${host}:${server.address().port}`,
    spki,
    begin: pad => {
      requests = [];
      padded = pad;
    },
    requests: () => requests,
    close: () => new Promise(accept => server.close(accept)),
  };
}

function observeLoad(preferredRuntime) {
  if (preferredRuntime) {
    localStorage.setItem('manifoldcad-last-runtime', preferredRuntime);
  }
  const load = window.benchmarkLoad = {
    origin: performance.timeOrigin,
    controlled: Boolean(navigator.serviceWorker.controller),
    times: {},
  };
  const mark = name => load.times[name] ??= performance.now();
  document.addEventListener('load', event => {
    if (event.target.id === 'viewer' &&
        event.target.src?.endsWith('first-model.glb')) {
      mark('prebuilt');
    }
  }, true);

  const sampleRun = () => {
    if (load.workerReady && document.querySelector('#compile:enabled')) {
      mark('run_ready');
    }
  };
  const post = Worker.prototype.postMessage;
  Worker.prototype.postMessage = function(message, ...rest) {
    if (message?.type === 'initialize' && message.manifoldWasmUrl) {
      load.wasm = new URL(message.manifoldWasmUrl, location.href).pathname;
      this.addEventListener('message', event => {
        if (event.data?.type !== 'ready') return;
        load.workerReady = true;
        sampleRun();
      });
    }
    return post.call(this, message, ...rest);
  };
  const observer = new MutationObserver(() => {
    sampleRun();
    if (load.times.editor_usable == null &&
        document.querySelector('.monaco-editor .view-lines')?.textContent.trim()) {
      mark('editor_usable');
    }
    if (document.querySelector('#viewer')?.src?.startsWith('blob:')) {
      mark('first_model');
      if (load.times.editor_usable != null && load.times.run_ready != null) {
        observer.disconnect();
      }
    }
  });
  observer.observe(document, {
    subtree: true, childList: true, characterData: true, attributes: true,
    attributeFilter: ['disabled', 'src'],
  });
}

async function measure(page, server, navigate, runtime, visit, padded = false) {
  server.begin(padded);
  const prebuilt = visit === 'plain';
  try {
    await navigate();
    await page.waitForFunction(prebuilt => {
      const {times} = window.benchmarkLoad;
      return times.editor_usable != null && times.run_ready != null &&
          times.first_model != null && (!prebuilt || times.prebuilt != null);
    }, {timeout, polling: 20}, prebuilt);
    await page.waitForFunction(
        () => Boolean(navigator.serviceWorker.controller), {timeout, polling: 100});
  } catch (error) {
    const diagnostic = await page.evaluate(() => ({
      load: window.benchmarkLoad,
      poster: document.querySelector('#poster')?.textContent,
      log: document.querySelector('#console-log')?.textContent,
    })).catch(() => null);
    throw new Error(JSON.stringify(diagnostic), {cause: error});
  }

  const load = await page.evaluate(() => ({
    ...window.benchmarkLoad,
    runtime: document.querySelector('#version-current').textContent,
    version: document.querySelector('#build-info').textContent.split(' ')[1],
    commit: document.querySelector('#build-info').href.split('/').at(-1),
    navigation: performance.getEntriesByType('navigation')[0].type,
  }));
  const expectedRuntime = runtime === 'alpha' ? '\u03b1' : `v${runtime}`;
  if (load.runtime !== expectedRuntime ||
      (visit === 'repeat' ? !load.controlled || load.navigation !== 'reload' :
                           load.controlled || load.navigation !== 'navigate')) {
    throw new Error(`Unexpected runtime or navigation: ${JSON.stringify(load)}`);
  }

  // Retain the startup downloads after the model, including SW precaching.
  const requests = server.requests();
  const deadline = now() + timeout;
  while (requests.some(request => request.end == null || now() - request.end < 500)) {
    if (now() > deadline) throw new Error('Startup requests did not settle');
    await delay(50);
  }
  if (requests.some(request => request.status === 404)) {
    throw new Error('Missing assets: ' +
                    requests.filter(request => request.status === 404).map(request => request.path).join(', '));
  }

  const firstModelAt = load.origin + load.times.first_model;
  if (visit !== 'repeat' &&
      !requests.some(request => request.path === load.wasm &&
                     request.complete && request.bytes > 0 && request.end <= firstModelAt)) {
    throw new Error(`No completed ${load.wasm} download before the first model`);
  }
  const milestones = Object.fromEntries(Object.entries(load.times).map(([name, ms]) => {
    const bytes = Object.fromEntries(kinds.map(kind => [kind, 0]));
    for (const request of requests) {
      for (const [at, count] of request.chunks) {
        if (at <= load.origin + ms) bytes[request.kind] += count;
      }
    }
    return [name, {ms: round(ms), bytes}];
  }));
  const trace = requests.map(request => ({
    path: request.path,
    kind: request.kind,
    status: request.status,
    start_ms: round(request.start - load.origin),
    first_byte_ms: request.first == null ? null : round(request.first - load.origin),
    end_ms: round(request.end - load.origin),
    bytes: request.bytes,
    complete: request.complete,
  }));
  return {milestones, trace, version: load.version, commit: load.commit};
}

async function run(server, visit, runtime) {
  const padded = visit === 'plain-padded';
  if (padded) visit = 'plain';
  // Puppeteer gives each launch a fresh temporary profile and removes it on close.
  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_BIN ?? '/usr/bin/google-chrome',
    headless: true,
    args: [
      '--no-sandbox', '--disable-3d-apis', '--no-proxy-server',
      `--ignore-certificate-errors-spki-list=${server.spki}`,
      `--host-resolver-rules=MAP ${host} 127.0.0.1, MAP * ~NOTFOUND`,
    ],
  });
  try {
    const page = await browser.newPage();
    await page.evaluateOnNewDocument(
        observeLoad, runtime === 'alpha' && !scripts[visit] ? 'alpha' : null);
    const link = scripts[visit] ? `#v=${runtime}&` + encodeURIComponent(
        "Load benchmark<code>import {Manifold} from 'manifold-3d/manifoldCAD';\n" +
        scripts[visit]) : '';
    const options = {waitUntil: 'domcontentloaded', timeout};
    let sample = await measure(
        page, server, () => page.goto(server.origin + '/' + link, options),
        runtime, visit === 'repeat' ? 'plain' : visit, padded);
    if (visit === 'repeat') {
      sample = await measure(page, server, () => page.reload(options), runtime, visit);
    }
    metadata.browser ??= await browser.version();
    return sample;
  } finally {
    await browser.close();
  }
}

function summarize(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  return {samples, median: sorted[sorted.length >> 1]};
}

function summarizeCell(runs) {
  const ordered = runs.map(({milestones}, index) => [milestones.first_model.ms, index])
                      .sort(([a], [b]) => a - b);
  const median = ordered[ordered.length >> 1][1];
  const {milestones, trace} = runs[median];
  return {
    milestones: Object.fromEntries(Object.keys(milestones).map(name => [
      name, {
        ms: summarize(runs.map(run => run.milestones[name].ms)),
        bytes: Object.fromEntries(kinds.map(kind => [
          kind, summarize(runs.map(run => run.milestones[name].bytes[kind])),
        ])),
      },
    ])),
    median_run: {number: median + 1, requests: trace},
  };
}

const built = join(import.meta.dirname, 'dist');
const releases = (await readdir(join(built, 'runtime')))
                     .filter(name => /^v\d+$/.test(name))
                     .map(name => name.slice(1))
                     .sort((a, b) => Number(a) - Number(b));
const release = releases.at(-1);
if (!release) throw new Error('No release runtime in ' + built);
const files = await loadFiles(built);
const metadata = {};
const results = {metadata, repeats, wasm_pad_bytes: wasmPadBytes, cells: []};
const markdown = [
  '### Editor load benchmark', '',
  '| Network | Runtime | Visit | Prebuilt (ms) | Editor usable (ms) | Run ready (ms) | First model (ms) | Before Run ready (KB) |',
  '|---|---|---|---:|---:|---:|---:|---:|',
];
const scratch = await mkdtemp(join(tmpdir(), 'editor-load-'));
try {
  for (const [network, settings] of Object.entries(networks)) {
    const server = await serve(files, settings, scratch);
    try {
      for (const [runtime, version] of [['release', release], ['alpha', 'alpha']]) {
        for (const visit of visits) {
          const group = [{visit, runs: []}];
          if (network === 'Fast 4G' && runtime === 'alpha' && visit === 'plain') {
            group.push({visit: 'plain-padded', runs: []});
          }
          for (let i = 0; i < repeats; i++) {
            for (const {visit, runs} of group) {
              try {
                const sample = await run(server, visit, version);
                if (runtime === 'alpha') {
                  metadata.commit_sha = sample.commit;
                }
                runs.push(sample);
              } catch (error) {
                throw new Error(`${network} / ${runtime} / ${visit} / run ${i + 1}`, {cause: error});
              }
              console.log(`${network} / ${runtime} / ${visit} / ${i + 1} of ${repeats}: ` +
                          `${runs.at(-1).milestones.first_model.ms} ms to first model`);
            }
          }
          for (const {visit, runs} of group) {
            const cell = {
              network, runtime, runtime_version: runs[0].version, visit,
              ...summarizeCell(runs),
            };
            results.cells.push(cell);
            const {milestones} = cell;
            const total = summarize(runs.map(({milestones}) =>
              Object.values(milestones.run_ready.bytes).reduce((sum, bytes) => sum + bytes, 0)));
            markdown.push(`| ${network} | ${runtime} (${cell.runtime_version}) | ${visit} | ` +
                          `${milestones.prebuilt?.ms.median ?? '-'} | ${milestones.editor_usable.ms.median} | ` +
                          `${milestones.run_ready.ms.median} | ${milestones.first_model.ms.median} | ${(total.median / 1024).toFixed(1)} |`);
          }
        }
      }
    } finally {
      await server.close();
    }
  }
} finally {
  await rm(scratch, {recursive: true, force: true});
}
await mkdir(dirname(output), {recursive: true});
await writeFile(output, JSON.stringify(results) + '\n');
markdown.push('', `Browser: ${metadata.browser}. ${repeats} runs per cell. Times are medians.`, '');
const summary = markdown.join('\n');
console.log(summary);
if (process.env.GITHUB_STEP_SUMMARY) {
  await appendFile(process.env.GITHUB_STEP_SUMMARY, summary + '\n');
}
