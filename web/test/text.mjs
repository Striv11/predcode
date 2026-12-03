// Text mode: codec, internals export, and learning on real WASM.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { loadWasm, Predictor, step, encodeText, symbolLabel, TEXT_VOCAB, TEXT_OTHER } from "../predcode.mjs";

assert.deepEqual(encodeText("ab  c"), [0, 1, 26, 2]);
assert.deepEqual(encodeText("Café!"), [2, 0, 5, 4, TEXT_OTHER]);
assert.deepEqual(encodeText(""), []);
assert.ok(encodeText("héllo wörld 42 ☃").every((s) => s >= 0 && s < TEXT_VOCAB));
assert.equal(symbolLabel(26), "␣");
assert.equal(symbolLabel(0), "a");

const w = await loadWasm(readFileSync("target/wasm32-unknown-unknown/release/predcode.wasm"));
const m = new Predictor(w, TEXT_VOCAB, 32);
const zero = m.internals();
assert.equal(zero.state.length, 32);
assert.ok(zero.state.every((x) => x === 0), "fresh state is zero");

const text = encodeText("the cat sat on the mat. the cat sat on the mat. ".repeat(1));
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const passes = [];
for (let p = 0; p < 40; p++) passes.push(mean(text.map((s) => step(m, s).bits)));
assert.ok(passes[39] < passes[0] * 0.3, `bits/char should fall: ${passes[0]} -> ${passes[39]}`);

const { state, error } = m.internals();
assert.ok(state.some((x) => x !== 0) && Array.from(state).every(Number.isFinite));
assert.ok(error.some((x) => x !== 0));
m.reset();
assert.ok(m.internals().error.every((x) => x === 0), "reset clears errors");
m.free();
console.log(`text ok: bits/char ${passes[0].toFixed(2)} -> ${passes[39].toFixed(2)}`);
