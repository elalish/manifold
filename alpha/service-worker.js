// The editor that used to be in this folder registered a service worker here,
// and it can keep serving that editor from its cache. Browsers fetch this file
// to update it, so this version replaces it: it deletes the folder's caches,
// unregisters itself and reloads its pages, which then reach index.html here.
self.addEventListener('install', () => self.skipWaiting());

self.addEventListener('activate', event => {
  const scope = self.registration.scope;
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(
        keys.filter(key => key.startsWith(`manifoldCAD-cache:${scope}:`))
            .map(key => caches.delete(key)));
    await self.registration.unregister();
    const windows = await self.clients.matchAll({type: 'window'});
    await Promise.all(windows.map(client => client.navigate(client.url)));
  })());
});
