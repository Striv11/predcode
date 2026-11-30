# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-11-30 (Day 1)
- Chose predcode (Rust → WASM predictive-coding sequence learner) from the Cognition & AI backlog: new language and domain versus this week's other starts.
- Built the dependency-free core: seeded RNG, one-level predictive-coding model (prior, prediction, gradient inference, local weight updates), `run_pass`, and a CLI.
- Tests: first-order cycle learned (surprisal down >75%, accuracy >95%), branching pattern beats chance, reproducibility, valid distribution. `bash check.sh` passes.
- Learned: a first-order input path is enough for simple cycles, but the branching pattern only just clears chance, which motivates the hierarchy on day 2.
- Next: two stacked levels with top-down predictions.
