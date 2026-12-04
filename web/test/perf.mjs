// Performance and size budgets on the real WASM (PLAN day 6).
import { readFileSync, statSync } from "node:fs";
import assert from "node:assert/strict";
import { loadWasm, Predictor, TEXT_VOCAB } from "../predcode.mjs";

const WASM = "target/wasm32-unknown-unknown/release/predcode.wasm";
const MIN_SYMBOLS_PER_SEC = 20000; // at hidden=32
const MAX_BYTES = 200 * 1024; // wasm + js + html shipped to the browser

const w = await loadWasm(readFileSync(WASM));
const m = new Predictor(w, TEXT_VOCAB, 32);
const N = 20000;
const seq = Array.from({ length: N }, (_, i) => (i * 7 + (i >> 3)) % TEXT_VOCAB);
for (let i = 0; i < 500; i++) m.observe(seq[i]); // warm-up
// Best of 3 runs reduces noise from shared CI machines.
let best = 0;
for (let r = 0; r < 3; r++) {
  const t0 = performance.now();
  for (let i = 0; i < N; i++) {
    m.predict();
    m.observe(seq[i]);
  }
  best = Math.max(best, N / ((performance.now() - t0) / 1000));
}
m.free();
assert.ok(best >= MIN_SYMBOLS_PER_SEC, `throughput ${best.toFixed(0)} symbols/s below budget ${MIN_SYMBOLS_PER_SEC}`);

const files = [WASM, "web/app.js", "web/predcode.mjs", "web/index.html"];
const total = files.reduce((s, f) => s + statSync(f).size, 0);
assert.ok(total < MAX_BYTES, `shipped size ${total} B exceeds ${MAX_BYTES} B`);
console.log(`perf ok: ${best.toFixed(0)} predict+observe/s at hidden=32, shipped ${(total / 1024).toFixed(1)} KB`);
