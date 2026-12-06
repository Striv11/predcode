# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-11-30 (Day 1)
- Chose predcode (Rust → WASM predictive-coding sequence learner) from the Cognition & AI backlog: new language and domain versus this week's other starts.
- Built the dependency-free core: seeded RNG, one-level predictive-coding model (prior, prediction, gradient inference, local weight updates), `run_pass`, and a CLI.
- Tests: first-order cycle learned (surprisal down >75%, accuracy >95%), branching pattern beats chance, reproducibility, valid distribution. `bash check.sh` passes.
- Learned: a first-order input path is enough for simple cycles, but the branching pattern only just clears chance, which motivates the hierarchy on day 2.
- Next: two stacked levels with top-down predictions.

## 2026-11-30 (Day 2)
- Added `src/hier.rs`: a two-level predictive-coding model (level 2 predicts level 1 top-down, level 1 predicts the symbol; joint inference on both states; local updates; per-level errors in `HierStep.level_errors`; `param_count()` for budget matching). Tests in `tests/hierarchy.rs`, and `examples/compare.rs` for the 1-vs-2-level comparison.
- **The Day 2 acceptance criterion is NOT met.** On the period-8 de Bruijn sequence (3 symbols of memory) the one-level model still wins at equal parameter count (about 0.03–0.08 bits vs 0.2–1.3 bits for the hierarchy, 5 seeds). I tried a leaky level 2 (worse), slower/faster learning rates and more inference steps (little change), and symbol input into level 2 (clear gain, still short). I did not weaken the claim: the test asserts only that the hierarchy learns the task well below chance (<0.5 bits vs 1.0).
- Learned: stacking a second recurrent layer under purely local learning makes training slower and seed-sensitive; the extra level is not free memory.
- Next: make the hierarchy actually earn its keep (ideas: error-weighted/precision-scaled level 2, slower level-2 learning rate, a task with true multi-timescale structure) before moving to WASM; if it still loses, revisit the criterion in PLAN.md.

## 2026-12-01 (Day 3)
- Day 2's hierarchy criterion is still unmet (rerun of `examples/compare`: flat 0.034–0.080 bits vs hier 0.198–1.286). I did not retune it today; WASM was independent of it and the next milestone. It stays `[~]` and needs a decision: a task with real multi-timescale structure, or relaxing the criterion.
- Added `src/ffi.rs`: raw `extern "C"` API (`pc_new/observe/predict/reset/free`, f32 buffer alloc/free). Invalid arguments return null/-1/0 rather than panicking, since a panic would trap the WASM instance.
- `examples/golden.rs` prints native surprisals for a fixed sequence; `web/test/parity.mjs` loads the release `.wasm` and compares: max diff 5.7e-7 (budget 1e-4). `tests/ffi.rs` covers the FFI natively, including bad input.
- `check.sh` now builds the wasm32 target and runs the Node test; it is mandatory when `CI` is set and skipped with a message locally if the toolchain is missing.
- Only the one-level model is exported; the hierarchy is not in WASM yet.
- Next: Day 4 web UI, melody mode (piano roll, WebAudio, probability bars, surprise sparkline) on top of these exports.

## 2026-12-02 (Day 4)
- Built melody mode: `web/predcode.mjs` (WASM wrapper, presets), `web/app.js` + `web/index.html` (16-step piano roll, WebAudio tones, predicted-next-note bars with the actual note highlighted, surprise sparkline, per-pass bits/note, empty and load-error states, space/r shortcuts, light/dark).
- `web/test/melody.mjs` (run by `check.sh`): on the real WASM, bits/note falls 2.90 -> 0.50 over 30 passes of the arpeggio preset and top-1 accuracy is 13/16 after training.
- The Pages workflow now builds the wasm and copies it into `web/`; `web/predcode.wasm` is git-ignored.
- Checked the page loads without error and fits 375px using headless Chromium screenshots. Not yet verified: audio, interactive clicking (no browser e2e until day 6), tap-target size of the roll cells (~16px at 375px, probably too small).
- Day 2's hierarchy criterion is still unmet and untouched today; the hierarchy is not exposed in WASM.
- Learned: the local environment had CI=true but no wasm32 target, so `check.sh` failed until I installed it; the gate does what it says.
- Next: Day 5 text mode, hidden-state/error heatmaps (needs a state-export FFI function), theme toggle, loading state.

## 2026-12-03 (Day 5)
- Fixed first: nothing was broken, but the local toolchain lacked the wasm32 target so `check.sh` failed under `CI=true`; installed it and the full gate passes.
- Added `Model::state()` / `state_errors()` (per-unit ε from the latest observation, cleared on reset) and the FFI export `pc_internals(m, which, out)`; `tests/ffi.rs` covers values, reset and bad arguments. `Predictor.internals()` wraps it.
- Text mode: `encodeText` (a-z, collapsed whitespace, accents stripped, one shared symbol for everything else) and `web/test/text.mjs` (run by `check.sh`): on real WASM, bits/char falls 4.60 -> 0.16 over 40 passes of a repeated sentence.
- UI: mode switch (button or `m`), textarea with a moving highlight, 28-character probability bars, hidden-state and error heatmaps, light/dark toggle (overrides the OS preference), updated empty states.
- Verified with a throwaway scripted headless-Chromium run (switch with `m`, play, toggle theme, screenshot): no errors, bits/char fell from 4.8 guess level to 1.38 by pass 5. Not verified: audio, touch targets, heatmaps at 375px. No automated browser test yet.
- Limits: heatmaps are one level only because the hierarchy is still not exported to WASM; Day 2's "hierarchy beats one level" criterion remains unmet and untouched.
- Next: Day 6: Playwright e2e for load/train/switch/reset, a throughput benchmark budget (>= 20k symbols/s at hidden=32), a size budget test; consider larger roll tap targets.

## 2026-12-04 (Day 6)
- `check.sh` passed at the start (wasm32 target had to be re-installed in this environment).
- Added `web/test/perf.mjs`, run by `check.sh`: on the real WASM at hidden=32 it measures predict+observe throughput (best of 3 x 20k steps) against a 20k/s budget, and checks wasm+js+html stay under 200 KB. Measured about 37k/s (1.8x headroom) and 52 KB.
- Not done: Playwright e2e. It is not installed and I will not add a network dependency blindly; only system Chromium is present. Day 6 stays `[~]`.
- Day 2's hierarchy criterion is still unmet and untouched.
- Next: browser e2e (Playwright or a driver for system Chromium) for load/train/switch/reset; larger roll tap targets; then Day 7 polish.

## 2026-12-05 (Day 6, finished)
- `check.sh` initially failed only because the wasm32 target was missing again; reinstalled it.
- Added `web/test/e2e.mjs`, run by `check.sh`: serves `web/` plus the release wasm from a tiny Node server, launches system Chromium headless and drives it over the DevTools protocol with Node's built-in WebSocket (no npm packages). It checks load (play enabled, no error banner, no overflow at 375px), training (bits/note below guessing after 3 passes), reset, roll edit -> Custom preset, mode switch by button and `m`, text-mode training, space/r shortcuts, theme toggle, and no uncaught page errors. It skips locally without Chromium but fails under `CI`.
- Deviation: the plan said Playwright; I used raw CDP to avoid a network dependency. Day 6 is now done.
- Learned: Chromium's first start can take several seconds, so the DevTools port wait is generous; temp-dir cleanup races with Chromium exit, so cleanup waits for exit and is best effort.
- Not verified: audio, touch-target size of roll cells. Day 2's hierarchy criterion is still unmet and untouched.
- Next: Day 7 polish: screenshots in README, shareable URL state, larger roll tap targets, roadmap, v0.1.0 tag; decide on the Day 2 criterion.

## 2026-12-06 (Day 7, part 1)
- `check.sh` initially failed only because the wasm32 target was missing again; reinstalled it.
- Shareable URL state: `encodeShare`/`decodeShare` in `web/predcode.mjs` (`#m=melody&n=<16 digits>` or `#m=text&t=<text, max 500 chars>`; malformed hashes decode to null, never throw). A Share button updates the hash and copies the link; opening a hash restores mode, melody or text. `web/test/share.mjs` covers round trips and bad input; the e2e now reloads with melody and text hashes.
- Roll cells now have a 1.75rem minimum width (the roll scrolls horizontally inside its card at 375px) so taps are larger. Not verified by screenshot or on a real touch device.
- Learned: CDP `Page.navigate` to the same URL with a different hash is a same-document navigation and does not reload; the e2e goes via about:blank.
- Not done: README screenshots, live Pages link check (no network), roadmap, v0.1.0 tag (I should not tag until the Day 2 criterion is decided). Day 2's hierarchy criterion is still unmet and untouched.
- Next: README screenshots/landing section, roadmap, decide Day 2, then tag.
