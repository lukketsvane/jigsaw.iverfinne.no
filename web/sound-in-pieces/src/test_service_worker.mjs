import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const scope = "https://studio.example.com/";
const prefix = "sip:" + scope + ":";
const code = readFileSync(new URL("../public/sw.js", import.meta.url), "utf8");

function harness() {
  const handlers = new Map(), storage = new Map(), deleted = [];
  let network = async request => new Response("network:" + request.url);
  let brokenStorage = false;
  const makeCache = () => {
    const entries = new Map();
    const key = request => typeof request === "string" ? request : request.url;
    return {
      async addAll(requests) {
        for (const request of requests) entries.set(key(request), new Response("precache:" + key(request)));
      },
      async match(request) { return entries.get(key(request))?.clone(); },
      async put(request, response) {
        if (brokenStorage) throw Error("quota");
        entries.set(key(request), response.clone());
      },
    };
  };
  const caches = {
    async keys() { return [...storage.keys()]; },
    async open(name) {
      if (!storage.has(name)) storage.set(name, makeCache());
      return storage.get(name);
    },
    async delete(name) { deleted.push(name); return storage.delete(name); },
  };
  const self = {
    registration: {scope},
    clients: {async claim() {}},
    async skipWaiting() {},
    addEventListener(type, handler) { handlers.set(type, handler); },
  };
  vm.runInNewContext(code, {self, caches, URL, Request, Response, fetch: req => network(req)});
  const lifecycle = async type => {
    let promise;
    handlers.get(type)({waitUntil(value) { promise = value; }});
    await promise;
  };
  const dispatch = (path, {mode = "cors", method = "GET", headers = {}} = {}) => {
    let promise;
    const request = {url: new URL(path, scope).href, mode, method, headers: new Headers(headers)};
    handlers.get("fetch")({request, respondWith(value) { promise = value; }});
    return promise;
  };
  return {
    storage, deleted, caches, lifecycle, dispatch,
    setNetwork(fn) { network = fn; },
    breakStorage() { brokenStorage = true; },
  };
}

test("installation precaches the shell and activation only deletes this scope's old cache", async () => {
  const h = harness();
  await h.caches.open(prefix + "old");
  await h.caches.open("other-project");
  await h.caches.open("sip:https://studio.example.com/another/:old");
  await h.lifecycle("install");
  await h.lifecycle("activate");
  assert.deepEqual(h.deleted, [prefix + "old"]);
  assert(h.storage.has("other-project"));
  assert(h.storage.has("sip:https://studio.example.com/another/:old"));
  const current = [...h.storage.keys()].find(k => k.startsWith(prefix));
  const cache = h.storage.get(current);
  assert(await cache.match(scope + "design.html"));
  assert(await cache.match(scope + "index.html"));
});

test("offline navigation returns the requested cached page, never the wrong page", async () => {
  const h = harness();
  await h.lifecycle("install");
  h.setNetwork(async () => { throw Error("offline"); });
  const result = await h.dispatch("design.html?seed=9", {mode: "navigate"});
  assert.equal(await result.text(), "precache:" + scope + "design.html");
  const home = await h.dispatch("", {mode: "navigate"});
  assert.equal(await home.text(), "precache:" + scope + "index.html");
  assert.equal(h.dispatch("unrelated", {mode: "navigate"}), undefined);
});

test("HTTP errors never poison a cached navigation", async () => {
  const h = harness();
  await h.lifecycle("install");
  h.setNetwork(async () => new Response("server error", {status: 503}));
  const result = await h.dispatch("design.html", {mode: "navigate"});
  assert.equal(await result.text(), "precache:" + scope + "design.html");
  h.setNetwork(async () => new Response("updated design"));
  assert.equal(await (await h.dispatch("design.html", {mode: "navigate"})).text(), "updated design");
  h.setNetwork(async () => { throw Error("offline"); });
  assert.equal(await (await h.dispatch("design.html", {mode: "navigate"})).text(), "updated design");
});

test("unrelated requests, video, ranges and versioned URLs bypass the cache", () => {
  const h = harness();
  for (const url of ["https://other.example.com/img/hero-800.webp", "api/private", "media/box-tape.mp4", "img/hero-800.webp?x=1"]) {
    assert.equal(h.dispatch(url), undefined);
  }
  assert.equal(h.dispatch("img/hero-800.webp", {method:"POST"}), undefined);
  assert.equal(h.dispatch("img/hero-800.webp", {headers:{Range:"bytes=0-10"}}), undefined);
});

test("known static asset caches successful network responses and tolerates a full cache", async () => {
  const h = harness();
  await h.lifecycle("install");
  h.setNetwork(async () => new Response("image"));
  assert.equal(await (await h.dispatch("img/folio/01-press-bed.webp")).text(), "image");
  h.setNetwork(async () => { throw Error("offline"); });
  assert.equal(await (await h.dispatch("img/folio/01-press-bed.webp")).text(), "image");
  h.breakStorage();
  h.setNetwork(async () => new Response("uncacheable but successful"));
  assert.equal(await (await h.dispatch("img/folio/02-blue-rim.webp")).text(), "uncacheable but successful");
});
