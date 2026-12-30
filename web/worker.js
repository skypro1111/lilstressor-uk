// Web Worker for 100% in-browser Ukrainian word-stress inference (v22_pure FP32 ONNX).
// Supports seamless switching between Dense 8L (prod default) and Discourse-Depth 12L / 8L_fast.
// Nothing is sent to any server: after loading the WASM runtime & model once, everything stays offline in RAM/Cache.
"use strict";

const RUNTIME_FOLDER = new URL("vendor/ort-1.20.1/", self.location.href).href;
const RUNTIME_BINARY = "ort-wasm-simd-threaded.wasm";
const RUNTIME_BINARY_BYTES = 11246032;
const CACHE_NAME = "stressor-v22-pure-fp32";
const PROGRESS_INTERVAL = 80;

// Minimal valid ONNX model (Identity float32[1]) to trigger streaming WASM download first.
const TINY_MODEL = "CAg6NwoQCgF4EgF5IghJZGVudGl0eRIBZ1oPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCAhAR";

const SIGN_TOKEN = new URLSearchParams(self.location.search).get("__sign") || "";

function withSign(u) {
  if (!SIGN_TOKEN) return u;
  try {
    const url = new URL(u, self.location.href);
    if (url.origin === self.location.origin && !url.searchParams.has("__sign")) {
      url.searchParams.set("__sign", SIGN_TOKEN);
    }
    return url.href;
  } catch {
    return u;
  }
}

importScripts(withSign(RUNTIME_FOLDER + "ort.wasm.min.js"), withSign("tokenizer.js?v=1"));

let rootConfig = null;
let activeModel = null;
let session = null;
let activeThreads = 1;
let engineReady = false;

const post = (msg) => self.postMessage(msg);
const lastProgress = {};

function stage(key, state, details) {
  post(Object.assign({ type: "stage", key, state }, details));
}

function progress(key, received, total) {
  const now = performance.now();
  const finished = total > 0 && received >= total;
  if (!finished && key in lastProgress && now - lastProgress[key] < PROGRESS_INTERVAL) return;
  lastProgress[key] = now;
  stage(key, "run", total > 0 ? { received, total } : { received });
}

function countRuntimeDownload() {
  const plainFetch = self.fetch;
  self.fetch = async function (...args) {
    if (SIGN_TOKEN && typeof args[0] === "string") {
      args[0] = withSign(args[0]);
    }
    const response = await plainFetch.apply(self, args);
    try {
      const target = args[0];
      const url = String(target && typeof target === "object" && "url" in target ? target.url : target);
      if (!url.split(/[?#]/)[0].endsWith(RUNTIME_BINARY) || !response.ok || !response.body) return response;
      const total = Number(response.headers.get("content-length")) || RUNTIME_BINARY_BYTES;
      let received = 0;
      const counter = new TransformStream({
        transform(chunk, controller) {
          received += chunk.byteLength;
          progress("engine", received, total);
          controller.enqueue(chunk);
        },
      });
      return new Response(response.body.pipeThrough(counter), {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
      });
    } catch {
      return response;
    }
  };
}

async function fetchCachedBytes(url, stageKey, fallbackTotal) {
  const cacheKey = new URL(url, self.location.href).pathname + (url.includes("?") ? "?" + url.split("?")[1] : "");
  const cache = "caches" in self ? await caches.open(CACHE_NAME).catch(() => null) : null;
  if (cache) {
    const hit = await cache.match(cacheKey).catch(() => null);
    if (hit && hit.ok) {
      const buf = await hit.arrayBuffer();
      stage(stageKey, "done", { cached: true, total: buf.byteLength, received: buf.byteLength });
      return new Uint8Array(buf);
    }
  }

  const resp = await fetch(withSign(url));
  if (!resp.ok) throw new Error(`HTTP ${resp.status} при завантаженні ${url}`);
  const total = Number(resp.headers.get("content-length")) || fallbackTotal || 0;

  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    if (cache) cache.put(cacheKey, new Response(buf.slice(0), { headers: resp.headers })).catch(() => {});
    stage(stageKey, "done", { cached: false, total: buf.byteLength, received: buf.byteLength });
    return new Uint8Array(buf);
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    progress(stageKey, received, total);
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const ch of chunks) {
    out.set(ch, off);
    off += ch.byteLength;
  }
  if (cache) {
    cache
      .put(cacheKey, new Response(out.buffer.slice(0), { headers: { "Content-Type": "application/octet-stream" } }))
      .catch(() => {});
  }
  stage(stageKey, "done", { cached: false, total: received, received });
  return out;
}

function decodeBase64(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function ensureEngine() {
  if (engineReady) {
    stage("engine", "done");
    return;
  }
  stage("engine", "run");
  countRuntimeDownload();

  ort.env.wasm.wasmPaths = SIGN_TOKEN
    ? {
        mjs: withSign(RUNTIME_FOLDER + "ort-wasm-simd-threaded.mjs"),
        wasm: withSign(RUNTIME_FOLDER + "ort-wasm-simd-threaded.wasm"),
      }
    : RUNTIME_FOLDER;
  const reqThreads = Number(new URLSearchParams(self.location.search).get("threads") || "0");
  if (self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined") {
    const hw = Math.min(4, Math.max(1, self.navigator.hardwareConcurrency || 4));
    activeThreads = reqThreads > 0 ? Math.min(8, reqThreads) : hw;
  } else {
    activeThreads = 1;
  }
  ort.env.wasm.numThreads = activeThreads;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;

  const tiny = await ort.InferenceSession.create(decodeBase64(TINY_MODEL), { executionProviders: ["wasm"] });
  await tiny.release();
  engineReady = true;
  stage("engine", "done");

  if ("caches" in self) {
    for (const old of [
      "stressor-v3-fp32", "stressor-v4-fp32", "stressor-v5-fp32", "stressor-v6-fp32",
      "stressor-v7-fp32", "stressor-v9-fp32", "stressor-v95-fp32", "stressor-v11-fp32",
      "stressor-v12-fp32", "stressor-v17-fp32", "stressor-v21-fp32",
    ]) {
      caches.delete(old).catch(() => {});
    }
  }
}

async function ensureConfig() {
  if (rootConfig) return rootConfig;
  const cfgResp = await fetch(withSign("model/config.json?v=22"), { cache: "no-store" });
  if (!cfgResp.ok) throw new Error("Не вдалося завантажити model/config.json");
  rootConfig = await cfgResp.json();
  return rootConfig;
}

async function loadModel(modelId) {
  const t0 = performance.now();
  try {
    await ensureEngine();
    const cfg = await ensureConfig();
    const models = cfg.models || {};
    const chosenId = (modelId && models[modelId]) ? modelId : (cfg.default_model || "dense8l");
    const spec = models[chosenId] || cfg;

    stage("model", "run", { label: `Модель ${spec.short || chosenId}` });
    stage("compile", "wait");

    const modelUrl = `${spec.model_file}?v=${encodeURIComponent(spec.version || cfg.version)}`;
    const modelBytes = await fetchCachedBytes(modelUrl, "model", spec.model_bytes);

    stage("compile", "run");
    if (session) {
      try {
        await session.release();
      } catch {}
      session = null;
    }
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    activeModel = spec;
    stage("compile", "done");

    post({
      type: "ready",
      modelId: chosenId,
      modelSpec: spec,
      allModels: models,
      loadTime: performance.now() - t0,
      threads: activeThreads,
      parameters: spec.parameters,
      modelBytes: modelBytes.byteLength,
      version: spec.version,
    });
  } catch (err) {
    post({ type: "error", message: String(err && err.message ? err.message : err) });
  }
}

async function runStress(req) {
  try {
    if (!session || !activeModel) throw new Error("Модель ще завантажується");
    const T = self.StressorTokenizer;
    const t0 = performance.now();
    const clean = T.stripStressMarks(String(req.text || ""));
    const tokens = T.tokenizeText(clean);

    if (!tokens.length) {
      post({
        type: "done",
        id: req.id,
        modelId: activeModel.id,
        clean,
        stressed: clean,
        details: [],
        elapsedMs: performance.now() - t0,
        wordCount: 0,
      });
      return;
    }

    const maxWords = Math.min(180, activeModel.max_seq_words || 256);
    const chunks = T.chunkTokens(tokens, maxWords);
    const allPos = [];
    const allDetails = [];

    for (const ch of chunks) {
      const b = T.buildChunkTensors(ch, activeModel);
      const feeds = {
        char_ids: new ort.Tensor("int64", b.charIds, [1, b.W, b.C]),
        char_mask: new ort.Tensor("bool", b.charMask, [1, b.W, b.C]),
        vowel_mask: new ort.Tensor("bool", b.vowelMask, [1, b.W, b.C]),
        upper_mask: new ort.Tensor("bool", b.upperMask, [1, b.W, b.C]),
        word_mask: new ort.Tensor("bool", b.wordMask, [1, b.W]),
        uk_word_mask: new ort.Tensor("bool", b.ukWordMask, [1, b.W]),
        word_hash_ids: new ort.Tensor("int64", b.wordHashIds, [1, b.W]),
        ngram_ids: new ort.Tensor("int64", b.ngramIds, [1, b.W, b.G]),
      };
      const out = await session.run(feeds);
      const logits = out.stress_logits;
      const stride = logits.dims[2];
      const dec = T.decodeChunkLogits(ch, logits.data, stride, !!req.includeMono);
      for (const p of dec.stressPositions) allPos.push(p);
      for (const d of dec.details) allDetails.push(d);
    }

    let mark = T.ACUTE;
    let beforeVowel = false;
    if (req.mode === "plus_after") {
      mark = "+";
      beforeVowel = false;
    } else if (req.mode === "plus_before") {
      mark = "+";
      beforeVowel = true;
    }
    const stressed = T.insertStressMarks(clean, allPos, mark, beforeVowel);
    const elapsedMs = performance.now() - t0;

    post({
      type: "done",
      id: req.id,
      modelId: activeModel.id,
      clean,
      stressed,
      details: allDetails,
      elapsedMs,
      wordCount: allDetails.length,
    });
  } catch (err) {
    post({ type: "error", id: req.id, message: String(err && err.message ? err.message : err) });
  }
}

self.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "load") loadModel(msg.modelId);
  else if (msg.type === "stress") runStress(msg);
};
