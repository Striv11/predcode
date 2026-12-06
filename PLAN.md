# Plan

Seven-day arc. Every milestone has acceptance criteria that can be checked by a test or a command.

| Day | Milestone | Acceptance criteria | Status |
|-----|-----------|---------------------|--------|
| 1 | Rust core: one-level predictive-coding model | `cargo test` shows the model cuts surprisal by >75% and reaches >95% accuracy on a repeating 4-symbol cycle; seeded runs are bit-reproducible; `predict()` is a valid distribution; CLI prints falling bits/symbol; `bash check.sh` passes | [x] |
| 2 | Hierarchy: two stacked levels with top-down predictions | A 2-level model beats the 1-level model (lower bits/symbol, same parameter budget) on a period-8 sequence needing 3 symbols of memory; per-level error exposed via API; test asserts this | [~] implemented; "beats 1-level" criterion not met yet, see WORKLOG |
| 3 | WASM bindings (raw `extern "C"`, no wasm-bindgen) | `cargo build --target wasm32-unknown-unknown --release` succeeds in CI; a Node test loads the .wasm and reproduces native surprisal within 1e-4 on a fixed sequence | [x] native/WASM parity 5.7e-7; CI builds wasm32 and runs `web/test/parity.mjs` |
| 4 | Web UI v1: melody mode | Static page: piano-roll input, play with WebAudio, live predicted-next-note probability bars, surprise sparkline; works at 375px width; empty state explains what to do | [x] verified by headless-Chromium screenshot at 375px; `web/test/melody.mjs` tests the model wrapper (no browser e2e yet, that is day 6) |
| 5 | Text mode and visualization of internals | Paste text, watch bits/symbol fall; hidden-state and error heatmaps per level; light/dark theme; keyboard shortcuts (space play/pause, r reset, m mode); loading/error states | [x] text mode, state + error heatmaps (one level only; hierarchy not in WASM), theme toggle, shortcuts verified with a scripted headless-Chromium run; no automated browser test yet (day 6) |
| 6 | Tests and performance | Playwright e2e for core flows (load, train melody, switch mode, reset); benchmark: >= 20k symbols/s at hidden=32 in WASM, enforced by a budget test; lighthouse-style size budget (<200 KB wasm+js) | [x] `web/test/perf.mjs` (~38k/s, 52 KB) and `web/test/e2e.mjs`: browser e2e via system Chromium over raw CDP instead of Playwright (no dependency/network); mandatory when `CI` is set |
| 7 | Polish and release | README screenshots, landing section, live Pages link verified, shareable URL state, roadmap updated, v0.1.0 tag | [~] shareable URL state done (`web/test/share.mjs` + e2e), roll tap targets enlarged; screenshots, Pages verification, roadmap, tag remain |

## Stretch
- Save/load trained weights as a file.
- Compare against a baseline n-gram model in the UI.
- Precision-weighted errors (attention-like gain).
