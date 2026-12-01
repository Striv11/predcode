// Loads the release .wasm and checks it reproduces native surprisals within 1e-4.
// Usage: node web/test/parity.mjs   (run from the repo root, after building both targets)
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";

const wasmPath = "target/wasm32-unknown-unknown/release/predcode.wasm";
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {});
const w = instance.exports;

const native = execFileSync("cargo", ["run", "-q", "--release", "--example", "golden"], {
  encoding: "utf8",
}).trim().split("\n").map(Number);

const cycle = [0, 1, 2, 3, 0, 1, 2, 2, 0, 1, 3, 3];
const seq = Array.from({ length: 240 }, (_, i) => cycle[i % cycle.length]);
const VOCAB = 4;
assert.equal(native.length, seq.length + VOCAB);

const m = w.pc_new(VOCAB, 16, 7, 0.05);
assert.notEqual(m, 0, "pc_new failed");
let maxDiff = 0;
seq.forEach((s, i) => {
  const bits = w.pc_observe(m, s, 1);
  maxDiff = Math.max(maxDiff, Math.abs(bits - native[i]));
});
const buf = w.pc_alloc_f32(VOCAB);
assert.equal(w.pc_predict(m, buf), VOCAB);
const probs = Array.from(new Float32Array(w.memory.buffer, buf, VOCAB));
probs.forEach((p, k) => (maxDiff = Math.max(maxDiff, Math.abs(p - native[seq.length + k]))));
assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-4, "probs must sum to 1");
assert.ok(maxDiff < 1e-4, `native/wasm mismatch: ${maxDiff}`);

// Error handling: bad arguments must not trap.
assert.equal(w.pc_new(1, 8, 1, 0.05), 0, "vocab<2 rejected");
assert.equal(w.pc_new(4, 8, 1, NaN), 0, "NaN lr rejected");
assert.equal(w.pc_observe(m, 99, 1), -1, "out-of-range symbol");
assert.equal(w.pc_observe(0, 0, 1), -1, "null handle");
assert.equal(w.pc_predict(0, buf), 0);
w.pc_reset(m);
w.pc_free_f32(buf, VOCAB);
w.pc_free(m);
w.pc_free(0);
console.log(`parity ok: ${seq.length} steps, max |native - wasm| = ${maxDiff.toExponential(2)}`);
