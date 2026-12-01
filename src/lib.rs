//! predcode: an online predictive-coding sequence learner.
pub mod ffi;
pub mod hier;
pub mod model;
pub mod rng;

pub use hier::{run_hier_pass, HierConfig, HierModel, HierStats, HierStep};
pub use model::{Config, Model, Step};

/// Aggregate statistics over a pass of a sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct PassStats {
    pub mean_surprisal: f32,
    pub accuracy: f32,
}

/// Run the model over `seq` once and report mean surprisal (bits/symbol) and accuracy.
pub fn run_pass(model: &mut Model, seq: &[usize], learn: bool) -> PassStats {
    let mut bits = 0.0;
    let mut hits = 0usize;
    for &s in seq {
        let st = model.observe(s, learn);
        bits += st.surprisal;
        hits += st.correct as usize;
    }
    let n = seq.len().max(1) as f32;
    PassStats {
        mean_surprisal: bits / n,
        accuracy: hits as f32 / n,
    }
}
