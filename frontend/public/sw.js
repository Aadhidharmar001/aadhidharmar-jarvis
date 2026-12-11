const CACHE_NAME = "jarvis-pwa-v7";
const ASSETS = [
  "/",
  "/static/styles/main.css",
  "/static/services/api.js",
  "/static/services/voice.js",
  "/static/components/waveform.js",
  "/static/pages/app.js",
  "/manifest.json"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("fetch", (event) => {
  if (event.request.url.includes("/api/")) {
    return;
  }
  event.respondWith(
    fetch(event.request).catch(() => caches.match(event.request))
  );
});
