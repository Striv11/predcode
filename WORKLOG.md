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
