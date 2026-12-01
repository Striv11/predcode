//! Prints per-step surprisal (bits) for a fixed sequence, one value per line.
//! The Node parity test (`web/test/parity.mjs`) compares the WASM build to this output.
use predcode::*;

/// The fixed sequence shared with the Node test.
pub fn sequence() -> Vec<usize> {
    [0usize, 1, 2, 3, 0, 1, 2, 2, 0, 1, 3, 3]
        .iter()
        .cycle()
        .take(240)
        .cloned()
        .collect()
}

fn main() {
    let mut c = Config::new(4, 16);
    c.seed = 7;
    c.lr = 0.05;
    let mut m = Model::new(c);
    for s in sequence() {
        println!("{:.7}", m.observe(s, true).surprisal);
    }
    for p in m.predict() {
        println!("{p:.7}");
    }
}
