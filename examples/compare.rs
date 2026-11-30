//! Compare 1-level vs 2-level at (roughly) equal parameter budgets on the period-8
//! de Bruijn sequence (next symbol depends on the last 3). Prints mean bits/symbol over seeds.
use predcode::*;
const DB: [usize; 8] = [0, 0, 0, 1, 0, 1, 1, 1];
fn main() {
    let s: Vec<usize> = DB.iter().cycle().take(800).cloned().collect();
    let seeds = 1..=5u64;
    for (h1, h2) in [(8, 8), (10, 8)] {
        let budget = HierConfig::new(2, h1, h2).param_count();
        let flat = (1..)
            .take_while(|h| h * h + 4 * h <= budget)
            .last()
            .unwrap();
        let (mut f, mut t) = (0.0, 0.0);
        for seed in seeds.clone() {
            let mut c = Config::new(2, flat);
            c.seed = seed;
            c.lr = 0.02;
            let mut m = Model::new(c);
            for _ in 0..25 {
                run_pass(&mut m, &s, true);
            }
            m.reset_state();
            f += run_pass(&mut m, &s, false).mean_surprisal / 5.0;
            let mut c = HierConfig::new(2, h1, h2);
            c.seed = seed;
            c.lr = 0.02;
            let mut m = HierModel::new(c);
            for _ in 0..25 {
                run_hier_pass(&mut m, &s, true);
            }
            m.reset_state();
            t += run_hier_pass(&mut m, &s, false).mean_surprisal / 5.0;
        }
        println!("budget {budget}: flat(h={flat}) {f:.3} bits, hier({h1},{h2}) {t:.3} bits");
    }
}
