// Copyright 2023 The Manifold Authors.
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

// A copy of the site under another path, such as a fork's or a preview,
// registers this worker under its own scope. Key the cache by scope so
// deployments do not share or evict each other's entries.
const cachePrefix = `manifoldCAD-cache:${self.registration.scope}:`;
// Changing the version discards every cached response: the new version starts
// with only the app shell and cannot run offline until opened online again.
const cacheName = `${cachePrefix}v5`;
const networkTimeoutMs = 3000;
// Without a cached copy to fall back to, wait longer for the network.
const uncachedTimeoutMs = 15000;

// Relative to this worker's location, so they resolve within the deployment
// this worker is scoped to rather than always hitting the site root.
// ./alpha/ forwards links and bookmarks from when alpha had its own folder.
const appShellAssets = [
  './',
  './index.html',
  './alpha/',
  './alpha/index.html',
  './manifest.json',
  './fonts/orbitron-black-webfont.ttf',
  './icons/close.png',
  './icons/docs.png',
  './icons/manifoldCAD.png',
  './icons/manifoldCADonly.png',
  './icons/ManifoldIcon.png',
  './icons/mengerSponge192.png',
  './icons/mengerSponge512.png',
  './icons/mengerSponge64.png',
  './icons/mengerSpongeMaskable192.png',
  './icons/mengerSpongeMaskable512.png',
  './icons/pause.png',
  './icons/pencil.png',
  './icons/play.png',
  './icons/redo.png',
  './icons/share.png',
  './icons/star.png',
  './icons/trash.png',
  './icons/undo.png'
];

const shouldHandleRequest = request => {
  if (request.method !== 'GET') return false;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return false;

  // Skip transient HTML proxy requests only.
  // Caching this can cause stale proxy-module lookup issues.
  if (url.searchParams.has('html-proxy')) return false;

  return true;
};

self.addEventListener('install', e => {
  e.waitUntil((async () => {
    const cache = await caches.open(cacheName);
    await cache.addAll(appShellAssets);
  })());
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
                  .then((keyList) => {
                    return Promise.all(keyList.map((key) => {
                      // Only evict stale caches belonging to this scope, so
                      // other deployments keep theirs. Caches named without
                      // a scope come from editors that no longer exist.
                      if ((key.startsWith(cachePrefix) && key !== cacheName) ||
                          /^manifoldCAD-cache-v\d+$/.test(key)) {
                        return caches.delete(key);
                      }
                    }));
                  })
                  .then(() => self.clients.claim()));
});

// Prefer the network so refreshes get updates, falling back to this version's
// cached response when the network fails, stalls before headers, or is non-OK.
// A request with nothing cached fails if headers stall for longer.
self.addEventListener('fetch', e => {
  if (!shouldHandleRequest(e.request)) {
    return;
  }

  e.respondWith((async () => {
    const cache = await caches.open(cacheName);
    const cachedResponse = await cache.match(e.request);
    const controller = new AbortController();
    const timeout = setTimeout(
        () => controller.abort(),
        cachedResponse ? networkTimeoutMs : uncachedTimeoutMs);

    try {
      const response = await fetch(e.request, {
                         signal: controller.signal
                       }).finally(() => clearTimeout(timeout));

      if (!response.ok && response.type !== 'opaque' && cachedResponse) {
        return cachedResponse;
      }

      // Only cache successful basic and opaque responses. A failed write, as
      // when storage is full, still returns the response.
      if (response.ok || response.type === 'opaque') {
        await cache.put(e.request, response.clone()).catch(() => {});
      }

      return response;
    } catch (error) {
      if (cachedResponse) {
        return cachedResponse;
      }

      console.debug('Service worker fetch failed:', e.request.url, error);
      return Response.error();
    }
  })());
});
