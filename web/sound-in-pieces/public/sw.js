// Generated from src/service-worker.js.in. Do not edit public/sw.js directly.
const VERSION = "88cd9b255e8603d7";
const CORE = ["./", "index.html", "manifest.webmanifest", "data/pieces.json", "fonts/plex-mono-400.woff2", "icons/favicon.svg", "icons/apple-touch-icon.png", "icons/icon-192.png", "img/hero-800.webp", "img/hero-1400.webp", "js/hero.js", "models/puzzle.js", "img/grain.png", "design.html", "js/designer.js", "js/home-cut.js", "js/pathnet-logo.js", "img/print-1600.webp"];
const ASSETS = new Set(["data/pieces.json", "design.html", "fonts/plex-mono-400.woff2", "icons/apple-touch-icon.png", "icons/favicon.svg", "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png", "img/angled-1376.webp", "img/angled-800.webp", "img/boxpouch-1376.webp", "img/boxpouch-800.webp", "img/exploded-1100.webp", "img/exploded-1500.webp", "img/exploded-700.webp", "img/folio/01-press-bed.webp", "img/folio/02-blue-rim.webp", "img/folio/03-terrain-island.webp", "img/folio/04-mirrored-specimen.webp", "img/folio/05-birch-light.webp", "img/folio/06-box-interior.webp", "img/folio/07-three-neighbours.webp", "img/folio/08-inlaid-face.webp", "img/folio/09-type-sorts.webp", "img/folio/10-cut-proof.webp", "img/freeform-1200.webp", "img/freeform-700.webp", "img/frontback-1376.webp", "img/frontback-800.webp", "img/grain.png", "img/hero-1400.webp", "img/hero-2000.webp", "img/hero-2480.webp", "img/hero-800.webp", "img/macro-1200.webp", "img/macro-700.webp", "img/opening-1400.webp", "img/opening-2112.webp", "img/opening-800.webp", "img/pack-open-1200.webp", "img/pack-open-1800.webp", "img/pack-open-700.webp", "img/print-1600.webp", "img/r-landscape-hero-1200.webp", "img/r-landscape-hero-2000.webp", "img/r-landscape-hero-700.webp", "img/r-original-hero-1200.webp", "img/r-original-hero-2000.webp", "img/r-original-hero-700.webp", "img/r-portrait-hero-1200.webp", "img/r-portrait-hero-2000.webp", "img/r-portrait-hero-700.webp", "img/r-wood-hero-1200.webp", "img/r-wood-hero-2000.webp", "img/r-wood-hero-700.webp", "img/seed-1-1200.webp", "img/seed-1-1800.webp", "img/seed-1-700.webp", "img/seed-2-1200.webp", "img/seed-2-1800.webp", "img/seed-2-700.webp", "img/seed-3-1200.webp", "img/seed-3-1800.webp", "img/seed-3-700.webp", "img/specimen-1100.webp", "img/specimen-1420.webp", "img/specimen-700.webp", "img/surface-1400.webp", "img/surface-2000.webp", "img/surface-2560.webp", "img/surface-800.webp", "img/tape-1320.webp", "img/tape-800.webp", "img/terrain-1400.webp", "img/terrain-1912.webp", "img/terrain-800.webp", "img/terrainform-1200.webp", "img/terrainform-700.webp", "index.html", "js/designer.js", "js/hero.js", "js/home-cut.js", "js/pathnet-logo.js", "manifest.webmanifest", "models/puzzle.js", "splash/launch-1125x2436.png", "splash/launch-1170x2532.png", "splash/launch-1179x2556.png", "splash/launch-1206x2622.png", "splash/launch-1242x2688.png", "splash/launch-1284x2778.png", "splash/launch-1290x2796.png", "splash/launch-1320x2868.png", "splash/launch-1488x2266.png", "splash/launch-1620x2160.png", "splash/launch-1640x2360.png", "splash/launch-1668x2388.png", "splash/launch-2048x2732.png", "splash/launch-750x1334.png", "splash/launch-828x1792.png"]);
const SCOPE = self.registration.scope;
const PREFIX = "sip:" + SCOPE + ":";
const CACHE = PREFIX + VERSION;

const absolute = path => new URL(path, SCOPE).href;

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await cache.addAll(CORE.map(path => new Request(absolute(path), {cache: "reload"})));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    // Never delete caches belonging to other apps or service-worker scopes.
    await Promise.all(keys.filter(key => key.startsWith(PREFIX) && key !== CACHE)
      .map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});

async function cached(key) {
  try {
    return await (await caches.open(CACHE)).match(key);
  } catch {
    return undefined;
  }
}

async function store(key, response) {
  // Storage failure must not turn a successful network response into an error.
  if (!response.ok || response.status !== 200 || response.type === "opaque") return;
  try {
    await (await caches.open(CACHE)).put(key, response.clone());
  } catch {
    // Cache may be unavailable, disabled, or full.
  }
}

async function navigate(request, key) {
  try {
    const response = await fetch(request);
    if (response.ok) {
      await store(key, response);
      return response;
    }
    // Preserve a real HTTP error if no cached copy exists.
    return (await cached(key)) || response;
  } catch {
    return (await cached(key)) || new Response("This page is unavailable offline.", {
      status: 503,
      headers: {"Content-Type": "text/plain; charset=utf-8"}
    });
  }
}

async function staticAsset(request, key) {
  const match = await cached(key);
  if (match) return match;
  const response = await fetch(request);
  await store(key, response);
  return response;
}

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== new URL(SCOPE).origin || !url.href.startsWith(SCOPE)) return;
  const relative = url.pathname.slice(new URL(SCOPE).pathname.length);
  if (relative.startsWith("media/") || request.headers.has("Range")) return;

  if (request.mode === "navigate") {
    // Known pages only; an offline design request must never receive the home page.
    if (relative === "" || relative === "index.html" || relative === "design.html") {
      const key = absolute(relative || "index.html");
      event.respondWith(navigate(request, key));
    }
    return;
  }

  // Cache only known, versioned static assets, not arbitrary same-origin APIs.
  if (!ASSETS.has(relative) || url.search) return;
  event.respondWith(staticAsset(request, absolute(relative)));
});
