// Tests the browser-facing wrapper against the real WASM build.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { loadWasm, Predictor, step, NOTES, PRESETS } from "../predcode.mjs";

const w = await loadWasm(readFileSync("target/wasm32-unknown-unknown/release/predcode.wasm"));
for (const [name, mel] of Object.entries(PRESETS)) {
  assert.equal(mel.length, 16, name);
  assert.ok(mel.every((n) => Number.isInteger(n) && n >= 0 && n < NOTES.length), name);
}

const m = new Predictor(w, NOTES.length);
const mel = PRESETS["Arpeggio"];
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const passes = [];
for (let p = 0; p < 30; p++) {
  const bits = mel.map((s) => step(m, s).bits);
  passes.push(mean(bits));
}
assert.ok(passes[29] < passes[0] * 0.25, `surprise should fall: ${passes[0]} -> ${passes[29]}`);

// After training, the model should predict the continuation of the loop.
m.reset();
let hits = 0;
for (let i = 0; i < 16; i++) {
  const { probs } = step(m, mel[i]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  if (probs.indexOf(Math.max(...probs)) === mel[i]) hits++;
}
assert.ok(hits >= 12, `top-1 accuracy after training: ${hits}/16`);
assert.throws(() => m.observe(99), /observe failed/);
m.free();
console.log(`melody ok: bits/note ${passes[0].toFixed(2)} -> ${passes[29].toFixed(2)}, top-1 ${hits}/16`);
