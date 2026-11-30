//! CLI: learn a text online and print how surprise falls per pass.
//! Usage: predcode [passes] < text   (default text: a built-in melody-like pattern)
use predcode::{run_pass, Config, Model};
use std::io::Read;

fn main() {
    let passes: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(8);
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).ok();
    if text.trim().is_empty() {
        text = "do re mi fa mi re do ".repeat(40);
    }
    let mut alphabet: Vec<char> = text.chars().collect();
    alphabet.sort_unstable();
    alphabet.dedup();
    let seq: Vec<usize> = text
        .chars()
        .map(|c| alphabet.binary_search(&c).unwrap())
        .collect();
    let mut model = Model::new(Config::new(alphabet.len().max(2), 32));
    println!(
        "symbols={} alphabet={} (uniform = {:.2} bits)",
        seq.len(),
        alphabet.len(),
        (alphabet.len() as f32).log2()
    );
    for pass in 1..=passes {
        model.reset_state();
        let s = run_pass(&mut model, &seq, true);
        println!(
            "pass {pass:>2}: {:.3} bits/symbol, accuracy {:.1}%",
            s.mean_surprisal,
            s.accuracy * 100.0
        );
    }
}
