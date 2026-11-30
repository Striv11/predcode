use predcode::{run_hier_pass, HierConfig, HierModel};

/// De Bruijn sequence B(2,3): period 8, and the next symbol depends on the last 3 symbols.
const DB: [usize; 8] = [0, 0, 0, 1, 0, 1, 1, 1];

fn seq(reps: usize) -> Vec<usize> {
    DB.iter().cycle().take(8 * reps).cloned().collect()
}

fn train_hier(h1: usize, h2: usize, seed: u64) -> (f32, [f32; 2]) {
    let s = seq(100);
    let mut cfg = HierConfig::new(2, h1, h2);
    cfg.seed = seed;
    cfg.lr = 0.02;
    let mut m = HierModel::new(cfg);
    for _ in 0..25 {
        run_hier_pass(&mut m, &s, true);
    }
    m.reset_state();
    let st = run_hier_pass(&mut m, &s, false);
    (st.mean_surprisal, st.mean_level_errors)
}

/// The next symbol depends on 3 symbols of history; a memoryless guess costs 1 bit.
/// NOTE: at equal parameter budget the flat model currently still wins (see
/// `cargo run --release --example compare`), so this asserts only what is true today.
#[test]
fn hierarchy_learns_a_three_symbol_memory_task() {
    let mean: f32 = (1..=5).map(|s| train_hier(10, 8, s).0).sum::<f32>() / 5.0;
    assert!(mean < 0.5, "mean {mean:.3} bits (chance is 1.0)");
}

#[test]
fn level_errors_are_exposed_and_finite() {
    let (_, errs) = train_hier(10, 8, 1);
    assert!(errs.iter().all(|e| e.is_finite() && *e >= 0.0), "{errs:?}");
    assert!(errs[1] > 0.0, "level 2 should carry some error signal");
}

#[test]
fn hier_predict_is_a_distribution_and_reproducible() {
    let run = || {
        let mut m = HierModel::new(HierConfig::new(3, 6, 4));
        for s in [0, 1, 2, 1, 0] {
            m.observe(s, true);
        }
        m.predict()
    };
    let p = run();
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    assert!(p.iter().all(|&x| x >= 0.0));
    assert_eq!(p, run());
}
