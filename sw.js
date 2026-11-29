// Probas Foot : fonctionne hors ligne avec les dernières données téléchargées.
const V = 'pf-v1';
const SHELL = ['./', 'index.html', 'manifest.json', 'icon-192.png', 'icon-512.png', 'favicon.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(V).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

const network = async req => {   // réseau d'abord, copie de secours sinon
  const c = await caches.open(V);
  try {
    const r = await fetch(req);
    if (r.ok) c.put(req, r.clone());
    return r;
  } catch (e) {
    const m = await c.match(req, {ignoreSearch: true});
    if (m) return m;
    throw e;
  }
};
const cacheFirst = async req => {  // logos, polices : ne changent presque jamais
  const c = await caches.open(V);
  const m = await c.match(req);
  if (m) return m;
  const r = await fetch(req);
  if (r.ok || r.type === 'opaque') c.put(req, r.clone());
  return r;
};

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const u = new URL(req.url);
  if (u.origin === location.origin) {
    if (u.pathname.includes('/logos/') || /icon|favicon/.test(u.pathname)) e.respondWith(cacheFirst(req));
    else e.respondWith(network(req));
  } else if (/fonts\.(googleapis|gstatic)\.com|espncdn\.com/.test(u.hostname)) {
    e.respondWith(cacheFirst(req));
  }
});
