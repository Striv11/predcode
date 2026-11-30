use predcode::{run_pass, Config, Model};

fn cycle(pattern: &[usize], reps: usize) -> Vec<usize> {
    pattern
        .iter()
        .cycle()
        .take(pattern.len() * reps)
        .cloned()
        .collect()
}

#[test]
fn learns_a_first_order_cycle() {
    let seq = cycle(&[0, 1, 2, 3], 100);
    let mut m = Model::new(Config::new(4, 16));
    let first = run_pass(&mut m, &seq, true);
    for _ in 0..10 {
        run_pass(&mut m, &seq, true);
    }
    m.reset_state();
    let last = run_pass(&mut m, &seq, false);
    assert!(
        last.mean_surprisal < first.mean_surprisal * 0.25,
        "{first:?} -> {last:?}"
    );
    assert!(last.accuracy > 0.95, "{last:?}");
}

#[test]
fn learns_a_branching_pattern_better_than_chance() {
    // After 0 comes 1, after 1 comes 2 or 0 alternately: needs memory beyond one symbol.
    let seq = cycle(&[0, 1, 2, 1, 0, 1, 2, 1, 2, 1], 60);
    let mut m = Model::new(Config::new(3, 24));
    for _ in 0..30 {
        run_pass(&mut m, &seq, true);
    }
    m.reset_state();
    let s = run_pass(&mut m, &seq, false);
    assert!(s.mean_surprisal < 3f32.log2() * 0.8, "{s:?}");
}

#[test]
fn same_seed_is_reproducible() {
    let seq = cycle(&[0, 1, 0, 2], 20);
    let run = || {
        let mut m = Model::new(Config::new(3, 8));
        run_pass(&mut m, &seq, true)
    };
    assert_eq!(run(), run());
}

#[test]
fn predict_is_a_distribution() {
    let mut m = Model::new(Config::new(5, 8));
    m.observe(2, true);
    let p = m.predict();
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    assert!(p.iter().all(|&x| x >= 0.0));
}
