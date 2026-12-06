# predcode

> A brain-inspired sequence learner that learns melodies and text online and shows its predictions and surprise as it goes (Rust → WebAssembly).

**Live demo:** https://striv11.github.io/predcode/ (melody mode live)

![CI](https://github.com/Striv11/predcode/actions/workflows/ci.yml/badge.svg)

## Problem
Most sequence models are trained offline with backpropagation through time. Brains learn online, one observation at a time, using local error signals. This project is a small, inspectable model of that idea. It lets anyone watch what a predictive system expects, when it is surprised, and how that surprise fades as it learns, for musical phrases or text.

## Motivation
Predictive coding says a system keeps a generative model, predicts its input, and spends effort only on prediction errors. Building it from scratch (no ML framework, no dependencies) makes every step visible: prediction, inference by error minimisation, then local weight updates. Rust compiled to WASM means the whole thing runs in the browser with no server and no data leaving the device.

## Architecture
```
 x_{t-1}, h_{t-1}                 observe x_t
      │                                │
      ▼                                ▼
 prior ĥ = tanh(A h + B x) ──► p = softmax(C ĥ) ──► error e = x_t − p
      │                                                 │
      └──────── inference: relax h to minimise ◄────────┘
                F = ½‖h−ĥ‖² + CE(x_t, softmax(C h))
                          │
                          ▼
         local updates: ΔC ∝ e·hᵀ, ΔA,ΔB ∝ (h−ĥ)⊙tanh'
```
- `src/rng.rs`: deterministic xorshift PRNG (reproducible in native and WASM).
- `src/model.rs`: the predictive-coding model (`observe`, `predict`, `reset_state`).
- `src/hier.rs`: two-level model with top-down predictions and per-level errors.
- `src/ffi.rs`: raw `extern "C"` exports (`pc_new`, `pc_observe`, `pc_predict`, `pc_reset`, `pc_internals`, `pc_free`); errors return sentinel values, never panic.
- `src/lib.rs`: `run_pass` helper and statistics.
- `src/bin/predcode.rs`: CLI demo.
- `web/`: static site deployed to GitHub Pages. `predcode.mjs` wraps the WASM exports, `app.js` is the melody-mode UI (piano roll, WebAudio, probability bars, surprise sparkline). The Pages workflow builds `predcode.wasm` into `web/`; for local use run `cp target/wasm32-unknown-unknown/release/predcode.wasm web/ && python3 -m http.server -d web`.

Invariants: `predict()` always returns a probability distribution; the same seed gives identical runs; learning uses only local quantities (no backprop through time).

## Setup
Prerequisites: Rust stable (with `rustfmt` and `clippy`).
```
bash check.sh        # format check, clippy, tests
cargo run --release  # CLI demo

rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --release --lib
node web/test/parity.mjs   # WASM vs native surprisal, tolerance 1e-4
node web/test/melody.mjs   # browser wrapper: surprise falls on a looped melody
node web/test/text.mjs     # text codec, internals export, bits/char falls on repeated text
node web/test/perf.mjs     # budgets: >= 20k symbols/s at hidden=32, < 200 KB shipped
node web/test/e2e.mjs      # headless Chromium (CDP, no npm deps): load, train, reset, mode switch
```

## Demo
CLI (works today):
```
echo | cargo run -q --release
symbols=840 alphabet=9 (uniform = 3.17 bits)
pass  1: 0.892 bits/symbol, accuracy 72.3%
...
pass  8: 0.018 bits/symbol, accuracy 99.8%
```
Pipe any text on stdin and pass a pass count as the first argument. Browser modes: press `m` to switch. Text mode: paste text (a-z, space, one shared symbol for everything else) and watch bits/char fall. Both modes show heatmaps of the hidden state and the per-unit prediction error (one level; the hierarchy is not in WASM), a light/dark toggle, and a Share button that copies a link restoring your melody or text (state lives in the URL hash). Melody mode: write 16 notes on the piano roll, press Play (or space), and watch the predicted-next-note bars and surprise sparkline as the model learns the loop. See [PLAN.md](PLAN.md) for what is next.

## Design decisions & trade-offs
- Dependency-free core: slower than BLAS, but tiny, auditable and trivially WASM-compatible.
- Raw `extern "C"` exports instead of wasm-bindgen to keep the build toolchain minimal.
- Fixed-step gradient inference instead of exact solves: cheap and biologically plausible, at the cost of some accuracy.
- Two-level model (`src/hier.rs`) is in; on the period-8 task it does not yet beat the one-level model at equal parameters (`cargo run --release --example compare`).

## Roadmap
- [x] One-level model, tests, CLI
- [~] Two-level hierarchy (implemented; not yet better than one level)
- [x] WASM bindings and Node parity test
- [x] Web UI: melody mode, text mode, internals heatmaps, theme toggle and shortcuts done
- [~] Performance and size budgets enforced; Playwright e2e still to do
- [ ] Release v0.1.0

## License
MIT. See [LICENSE](LICENSE).
