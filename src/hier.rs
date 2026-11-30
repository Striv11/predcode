//! A two-level predictive-coding sequence model with top-down predictions.
//!
//! Level 1 (`h1`) predicts the symbol; level 2 (`h2`) sits above it and predicts level 1.
//!   ĥ2 = tanh(A2 h2_{t-1} + E h1_{t-1})            level-2 prior (driven by the lower level)
//!   ĥ1 = tanh(A1 h1_{t-1} + B x_{t-1} + D h2)      level-1 prior (top-down input from h2)
//!   p  = softmax(C ĥ1)
//! Inference relaxes both states on F = ½‖ε1‖² + ½‖ε2‖² + CE(x, softmax(C h1)), with
//! ε1 = h1 − ĥ1 and ε2 = h2 − ĥ2. Weight updates are local products of an error and the
//! activity that fed it; nothing is backpropagated through time.

use crate::model::softmax;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct HierConfig {
    pub vocab: usize,
    pub hidden1: usize,
    pub hidden2: usize,
    pub lr: f32,
    pub infer_steps: usize,
    pub infer_rate: f32,
    /// Leak of level 2 (0 = none): h2 prior = leak·h2_{t-1} + (1−leak)·tanh(…), a slower timescale.
    pub leak2: f32,
    pub seed: u64,
}

impl HierConfig {
    pub fn new(vocab: usize, hidden1: usize, hidden2: usize) -> Self {
        HierConfig {
            vocab,
            hidden1,
            hidden2,
            lr: 0.05,
            infer_steps: 8,
            infer_rate: 0.3,
            leak2: 0.0,
            seed: 1,
        }
    }

    /// Number of trainable weights.
    pub fn param_count(&self) -> usize {
        let (v, n1, n2) = (self.vocab, self.hidden1, self.hidden2);
        n1 * n1 + n1 * v + v * n1 + n1 * n2 + n2 * n2 + n2 * n1 + n2 * v
    }
}

/// Result of observing one symbol with the hierarchy.
#[derive(Clone, Debug)]
pub struct HierStep {
    pub p_actual: f32,
    /// Surprise in bits: −log2 p_actual.
    pub surprisal: f32,
    pub correct: bool,
    /// L2 norm of the state prediction error at each level: `[level1, level2]`.
    pub level_errors: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct HierModel {
    cfg: HierConfig,
    a1: Vec<f32>, // n1 × n1
    b: Vec<f32>,  // n1 × vocab
    c: Vec<f32>,  // vocab × n1
    d: Vec<f32>,  // n1 × n2 (top-down)
    a2: Vec<f32>, // n2 × n2
    e: Vec<f32>,  // n2 × n1 (bottom-up)
    f: Vec<f32>,  // n2 × vocab (symbol input to level 2)
    h1: Vec<f32>,
    h2: Vec<f32>,
    prev: Option<usize>,
}

fn init(rng: &mut Rng, len: usize, s: f32) -> Vec<f32> {
    (0..len).map(|_| rng.symmetric(s)).collect()
}

/// out[i] = Σ_j w[i*cols + j] * x[j]
fn matvec(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = w[i * cols..(i + 1) * cols]
            .iter()
            .zip(x)
            .map(|(a, b)| a * b)
            .sum();
    }
}

impl HierModel {
    pub fn new(cfg: HierConfig) -> Self {
        assert!(cfg.vocab >= 2 && cfg.hidden1 >= 1 && cfg.hidden2 >= 1);
        let mut rng = Rng::new(cfg.seed);
        let (v, n1, n2) = (cfg.vocab, cfg.hidden1, cfg.hidden2);
        HierModel {
            a1: init(&mut rng, n1 * n1, 0.5 / (n1 as f32).sqrt()),
            b: init(&mut rng, n1 * v, 0.5),
            c: init(&mut rng, v * n1, 0.1),
            d: init(&mut rng, n1 * n2, 0.5 / (n2 as f32).sqrt()),
            a2: init(&mut rng, n2 * n2, 0.5 / (n2 as f32).sqrt()),
            e: init(&mut rng, n2 * n1, 0.5 / (n1 as f32).sqrt()),
            f: init(&mut rng, n2 * v, 0.5),
            h1: vec![0.0; n1],
            h2: vec![0.0; n2],
            prev: None,
            cfg,
        }
    }

    pub fn config(&self) -> &HierConfig {
        &self.cfg
    }

    pub fn param_count(&self) -> usize {
        self.cfg.param_count()
    }

    pub fn reset_state(&mut self) {
        self.h1.iter_mut().for_each(|x| *x = 0.0);
        self.h2.iter_mut().for_each(|x| *x = 0.0);
        self.prev = None;
    }

    /// Level-2 prior from the previous states.
    fn prior2(&self) -> Vec<f32> {
        self.prior2_parts().0
    }

    /// `(prior, tanh part)`; the tanh part is needed for the derivative when learning.
    fn prior2_parts(&self) -> (Vec<f32>, Vec<f32>) {
        let (n1, n2) = (self.cfg.hidden1, self.cfg.hidden2);
        let mut s = vec![0.0; n2];
        let mut t = vec![0.0; n2];
        matvec(&self.a2, n2, &self.h2, &mut s);
        matvec(&self.e, n1, &self.h1, &mut t);
        let v = self.cfg.vocab;
        let th: Vec<f32> = (0..n2)
            .map(|j| {
                let inp = self.prev.map_or(0.0, |p| self.f[j * v + p]);
                (s[j] + t[j] + inp).tanh()
            })
            .collect();
        let l = self.cfg.leak2;
        let prior = th
            .iter()
            .zip(&self.h2)
            .map(|(x, h)| l * h + (1.0 - l) * x)
            .collect();
        (prior, th)
    }

    /// Level-1 prior given a level-2 state.
    fn prior1(&self, h2: &[f32]) -> Vec<f32> {
        let (n1, n2, v) = (self.cfg.hidden1, self.cfg.hidden2, self.cfg.vocab);
        let mut s = vec![0.0; n1];
        let mut t = vec![0.0; n1];
        matvec(&self.a1, n1, &self.h1, &mut s);
        matvec(&self.d, n2, h2, &mut t);
        for i in 0..n1 {
            s[i] += t[i];
            if let Some(p) = self.prev {
                s[i] += self.b[i * v + p];
            }
            s[i] = s[i].tanh();
        }
        s
    }

    fn probs(&self, h1: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0; self.cfg.vocab];
        matvec(&self.c, self.cfg.hidden1, h1, &mut logits);
        let mut p = vec![0.0; self.cfg.vocab];
        softmax(&logits, &mut p);
        p
    }

    /// Distribution over the next symbol given everything seen so far.
    pub fn predict(&self) -> Vec<f32> {
        let p2 = self.prior2();
        self.probs(&self.prior1(&p2))
    }

    pub fn observe(&mut self, sym: usize, learn: bool) -> HierStep {
        let (n1, n2, v) = (self.cfg.hidden1, self.cfg.hidden2, self.cfg.vocab);
        assert!(sym < v, "symbol out of range");
        let (prior2, th2) = self.prior2_parts();
        let prior1 = self.prior1(&prior2);
        let p0 = self.probs(&prior1);
        let p_actual = p0[sym].max(1e-9);
        let argmax = (0..v).max_by(|&i, &j| p0[i].total_cmp(&p0[j])).unwrap();

        let mut h1 = prior1.clone();
        let mut h2 = prior2.clone();
        for _ in 0..self.cfg.infer_steps {
            let p = self.probs(&h1);
            // Level-1 prior moves with h2, so recompute it for the current h2.
            let hat1 = self.prior1(&h2);
            let mut g1 = vec![0.0; n1]; // ε1 ⊙ tanh'(ĥ1)
            let mut new_h1 = h1.clone();
            for i in 0..n1 {
                let e1 = h1[i] - hat1[i];
                g1[i] = e1 * (1.0 - hat1[i] * hat1[i]);
                let top: f32 = (0..v)
                    .map(|k| self.c[k * n1 + i] * ((k == sym) as u8 as f32 - p[k]))
                    .sum();
                new_h1[i] -= self.cfg.infer_rate * (e1 - top);
            }
            for j in 0..n2 {
                let e2 = h2[j] - prior2[j];
                let down: f32 = (0..n1).map(|i| self.d[i * n2 + j] * g1[i]).sum();
                h2[j] -= self.cfg.infer_rate * (e2 - down);
            }
            h1 = new_h1;
        }
        let hat1 = self.prior1(&h2);
        let eps1: Vec<f32> = h1.iter().zip(&hat1).map(|(a, b)| a - b).collect();
        let eps2: Vec<f32> = h2.iter().zip(&prior2).map(|(a, b)| a - b).collect();
        let norm = |e: &[f32]| e.iter().map(|x| x * x).sum::<f32>().sqrt();
        let level_errors = [norm(&eps1), norm(&eps2)];

        if learn {
            let lr = self.cfg.lr;
            let p = self.probs(&h1);
            for k in 0..v {
                let e = (k == sym) as u8 as f32 - p[k];
                for j in 0..n1 {
                    self.c[k * n1 + j] += lr * e * h1[j];
                }
            }
            for i in 0..n1 {
                let g = eps1[i] * (1.0 - hat1[i] * hat1[i]) * lr;
                for j in 0..n1 {
                    self.a1[i * n1 + j] += g * self.h1[j];
                }
                for j in 0..n2 {
                    self.d[i * n2 + j] += g * h2[j];
                }
                if let Some(pv) = self.prev {
                    self.b[i * v + pv] += g;
                }
            }
            for j in 0..n2 {
                let g = eps2[j] * (1.0 - self.cfg.leak2) * (1.0 - th2[j] * th2[j]) * lr;
                for k in 0..n2 {
                    self.a2[j * n2 + k] += g * self.h2[k];
                }
                for k in 0..n1 {
                    self.e[j * n1 + k] += g * self.h1[k];
                }
                if let Some(pv) = self.prev {
                    self.f[j * v + pv] += g;
                }
            }
        }

        self.h1 = h1;
        self.h2 = h2;
        self.prev = Some(sym);
        HierStep {
            p_actual,
            surprisal: -p_actual.log2(),
            correct: argmax == sym,
            level_errors,
        }
    }
}

/// Run the hierarchy over `seq` once; returns `(mean surprisal, accuracy, mean level errors)`.
pub fn run_hier_pass(model: &mut HierModel, seq: &[usize], learn: bool) -> HierStats {
    let (mut bits, mut hits, mut errs) = (0.0, 0usize, [0.0f32; 2]);
    for &s in seq {
        let st = model.observe(s, learn);
        bits += st.surprisal;
        hits += st.correct as usize;
        errs[0] += st.level_errors[0];
        errs[1] += st.level_errors[1];
    }
    let n = seq.len().max(1) as f32;
    HierStats {
        mean_surprisal: bits / n,
        accuracy: hits as f32 / n,
        mean_level_errors: [errs[0] / n, errs[1] / n],
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HierStats {
    pub mean_surprisal: f32,
    pub accuracy: f32,
    pub mean_level_errors: [f32; 2],
}
