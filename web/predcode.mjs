// Thin JS wrapper over the raw C-ABI WASM exports. Works in browsers and Node.
export const NOTES = ["C5", "B4", "A4", "G4", "E4", "D4", "C4", "A3"]; // top → bottom of the roll
export const FREQS = [523.25, 493.88, 440.0, 392.0, 329.63, 293.66, 261.63, 220.0];

export class Predictor {
  constructor(exports, vocab, hidden = 24, seed = 7, lr = 0.05) {
    this.w = exports;
    this.vocab = vocab;
    this.handle = this.w.pc_new(vocab, hidden, seed, lr);
    this.hidden = hidden;
    this.buf = this.w.pc_alloc_f32(vocab);
    this.ibuf = this.w.pc_alloc_f32(hidden);
    if (!this.handle || !this.buf || !this.ibuf) throw new Error("predcode: could not allocate model");
  }
  /** Next-symbol distribution as a fresh Float32Array (copied out of WASM memory). */
  predict() {
    if (this.w.pc_predict(this.handle, this.buf) !== this.vocab) throw new Error("predict failed");
    return Float32Array.from(new Float32Array(this.w.memory.buffer, this.buf, this.vocab));
  }
  /** Observe a symbol; returns surprisal in bits. */
  observe(sym, learn = true) {
    const bits = this.w.pc_observe(this.handle, sym, learn ? 1 : 0);
    if (bits < 0) throw new Error(`observe failed for symbol ${sym}`);
    return bits;
  }
  /** Internals as fresh Float32Arrays: hidden state and per-unit state error (ε = h − ĥ). */
  internals() {
    const read = (which) => {
      if (this.w.pc_internals(this.handle, which, this.ibuf) !== this.hidden) throw new Error("internals failed");
      return Float32Array.from(new Float32Array(this.w.memory.buffer, this.ibuf, this.hidden));
    };
    return { state: read(0), error: read(1) };
  }
  reset() { this.w.pc_reset(this.handle); }
  free() {
    this.w.pc_free_f32(this.buf, this.vocab);
    this.w.pc_free_f32(this.ibuf, this.hidden);
    this.w.pc_free(this.handle);
    this.handle = 0;
    this.buf = 0;
    this.ibuf = 0;
  }
}

export async function loadWasm(source) {
  const { instance } = await WebAssembly.instantiate(source, {});
  return instance.exports;
}

/** Predict-then-observe one step: returns the pre-observation distribution and the surprisal. */
export function step(model, sym) {
  const probs = model.predict();
  const bits = model.observe(sym);
  return { probs, bits };
}

/** Preset melodies as arrays of row indices into NOTES (16 steps, one note each). */
export const PRESETS = {
  "Scale up/down": [6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3],
  "Twinkle": [6, 6, 3, 3, 2, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 6],
  "Arpeggio": [6, 4, 3, 0, 3, 4, 6, 4, 6, 4, 3, 0, 3, 4, 6, 4],
};

/** Text mode alphabet: a-z, space, and one shared symbol for everything else (digits, punctuation). */
export const TEXT_VOCAB = 28;
export const TEXT_OTHER = 27;
export function encodeText(str) {
  const out = [];
  for (const ch of str.toLowerCase().normalize("NFD")) {
    if (ch >= "a" && ch <= "z") out.push(ch.charCodeAt(0) - 97);
    else if (/[\u0300-\u036f]/.test(ch)) continue; // drop combining accents: "é" → "e"
    else if (/\s/.test(ch)) { if (out[out.length - 1] !== 26) out.push(26); } // collapse whitespace
    else out.push(TEXT_OTHER);
  }
  return out;
}
export function symbolLabel(sym) {
  return sym === 26 ? "␣" : sym === TEXT_OTHER ? "·" : String.fromCharCode(97 + sym);
}

// Shareable URL state: "#m=melody&n=<16 digits>" or "#m=text&t=<text>".
const MAX_SHARED_TEXT = 500;
export function encodeShare({ mode, melody, text }) {
  const p = new URLSearchParams();
  p.set("m", mode);
  if (mode === "text") p.set("t", text.slice(0, MAX_SHARED_TEXT));
  else p.set("n", melody.join(""));
  return p.toString();
}
// Returns null for anything malformed; never throws.
export function decodeShare(hash, steps = 16) {
  const p = new URLSearchParams(String(hash).replace(/^#/, ""));
  const mode = p.get("m");
  if (mode === "text") {
    const t = p.get("t");
    return t === null ? null : { mode, text: t.slice(0, MAX_SHARED_TEXT) };
  }
  if (mode === "melody") {
    const n = p.get("n") ?? "";
    if (n.length !== steps || ![...n].every((c) => c >= "0" && c < String(NOTES.length))) return null;
    return { mode, melody: [...n].map(Number) };
  }
  return null;
}
