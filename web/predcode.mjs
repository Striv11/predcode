// Thin JS wrapper over the raw C-ABI WASM exports. Works in browsers and Node.
export const NOTES = ["C5", "B4", "A4", "G4", "E4", "D4", "C4", "A3"]; // top → bottom of the roll
export const FREQS = [523.25, 493.88, 440.0, 392.0, 329.63, 293.66, 261.63, 220.0];

export class Predictor {
  constructor(exports, vocab, hidden = 24, seed = 7, lr = 0.05) {
    this.w = exports;
    this.vocab = vocab;
    this.handle = this.w.pc_new(vocab, hidden, seed, lr);
    this.buf = this.w.pc_alloc_f32(vocab);
    if (!this.handle || !this.buf) throw new Error("predcode: could not allocate model");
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
  reset() { this.w.pc_reset(this.handle); }
  free() {
    this.w.pc_free_f32(this.buf, this.vocab);
    this.w.pc_free(this.handle);
    this.handle = 0;
    this.buf = 0;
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
