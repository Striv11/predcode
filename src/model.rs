//! A one-level predictive-coding sequence model.
//!
//! Generative model: a hidden state `h` predicts the next symbol and the next hidden state.
//!   prior      ĥ_t = tanh(A h_{t-1} + B x_{t-1})
//!   prediction p_t = softmax(C ĥ_t)               (made *before* x_t is seen)
//! After x_t is observed, inference relaxes `h` to minimise the free energy
//!   F = ½‖h − ĥ‖² + CE(x_t, softmax(C h))
//! by gradient descent, then weights take local, error-driven updates (no backprop through time):
//!   ΔC ∝ (x − p(h)) hᵀ        ΔA ∝ (ε ⊙ tanh') h_{t-1}ᵀ        ΔB ∝ (ε ⊙ tanh') x_{t-1}ᵀ
//! where ε = h − ĥ is the state prediction error.

use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub hidden: usize,
    pub lr: f32,
    pub infer_steps: usize,
    pub infer_rate: f32,
    pub seed: u64,
}

impl Config {
    pub fn new(vocab: usize, hidden: usize) -> Self {
        Config {
            vocab,
            hidden,
            lr: 0.05,
            infer_steps: 8,
            infer_rate: 0.3,
            seed: 1,
        }
    }
}

/// Result of observing one symbol.
#[derive(Clone, Debug)]
pub struct Step {
    /// Probability the model assigned to the symbol that actually occurred.
    pub p_actual: f32,
    /// Surprise in bits: −log2 p_actual.
    pub surprisal: f32,
    /// Whether the argmax prediction was correct.
    pub correct: bool,
    /// L2 norm of the state prediction error ε.
    pub state_error: f32,
}

#[derive(Clone, Debug)]
pub struct Model {
    cfg: Config,
    a: Vec<f32>, // hidden × hidden
    b: Vec<f32>, // hidden × vocab
    c: Vec<f32>, // vocab × hidden
    h: Vec<f32>,
    /// Per-unit state prediction error ε = h − ĥ from the latest observation.
    eps: Vec<f32>,
    prev: Option<usize>,
    // scratch
    prior: Vec<f32>,
}

pub fn softmax(logits: &[f32], out: &mut [f32]) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for (o, &l) in out.iter_mut().zip(logits) {
        *o = (l - max).exp();
        sum += *o;
    }
    for o in out.iter_mut() {
        *o /= sum;
    }
}

impl Model {
    pub fn new(cfg: Config) -> Self {
        assert!(cfg.vocab >= 2 && cfg.hidden >= 1, "vocab>=2 and hidden>=1");
        let mut rng = Rng::new(cfg.seed);
        let (v, n) = (cfg.vocab, cfg.hidden);
        let mut init = |len: usize, s: f32| (0..len).map(|_| rng.symmetric(s)).collect::<Vec<_>>();
        let a = init(n * n, 0.5 / (n as f32).sqrt());
        let b = init(n * v, 0.5);
        let c = init(v * n, 0.1);
        Model {
            a,
            b,
            c,
            h: vec![0.0; n],
            eps: vec![0.0; n],
            prev: None,
            prior: vec![0.0; n],
            cfg,
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Current hidden state (length `hidden`).
    pub fn state(&self) -> &[f32] {
        &self.h
    }

    /// Per-unit state prediction error from the latest observation (zeros before any).
    pub fn state_errors(&self) -> &[f32] {
        &self.eps
    }

    /// Forget the running state (not the weights), e.g. between independent sequences.
    pub fn reset_state(&mut self) {
        self.h.iter_mut().for_each(|x| *x = 0.0);
        self.eps.iter_mut().for_each(|x| *x = 0.0);
        self.prev = None;
    }

    fn compute_prior(&self, out: &mut [f32]) {
        let n = self.cfg.hidden;
        for (i, o) in out.iter_mut().enumerate() {
            let mut s = 0.0;
            for j in 0..n {
                s += self.a[i * n + j] * self.h[j];
            }
            if let Some(p) = self.prev {
                s += self.b[i * self.cfg.vocab + p];
            }
            *o = s.tanh();
        }
    }

    fn logits(&self, state: &[f32], out: &mut [f32]) {
        let n = self.cfg.hidden;
        for (k, o) in out.iter_mut().enumerate() {
            *o = (0..n).map(|j| self.c[k * n + j] * state[j]).sum();
        }
    }

    /// Distribution over the next symbol given everything seen so far.
    pub fn predict(&self) -> Vec<f32> {
        let mut prior = vec![0.0; self.cfg.hidden];
        self.compute_prior(&mut prior);
        let mut logits = vec![0.0; self.cfg.vocab];
        self.logits(&prior, &mut logits);
        let mut p = vec![0.0; self.cfg.vocab];
        softmax(&logits, &mut p);
        p
    }

    /// Observe the next symbol: predict, infer, learn. Returns diagnostics.
    pub fn observe(&mut self, sym: usize, learn: bool) -> Step {
        assert!(sym < self.cfg.vocab, "symbol out of range");
        let (n, v) = (self.cfg.hidden, self.cfg.vocab);
        let mut prior = std::mem::take(&mut self.prior);
        self.compute_prior(&mut prior);

        let mut logits = vec![0.0; v];
        let mut p = vec![0.0; v];
        self.logits(&prior, &mut logits);
        softmax(&logits, &mut p);
        let p_actual = p[sym].max(1e-9);
        let argmax = (0..v).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap();

        // Inference: relax h toward lower free energy, starting from the prior.
        let mut h = prior.clone();
        let mut err = vec![0.0; v];
        for _ in 0..self.cfg.infer_steps {
            self.logits(&h, &mut logits);
            softmax(&logits, &mut p);
            for k in 0..v {
                err[k] = (k == sym) as u8 as f32 - p[k];
            }
            for i in 0..n {
                let top_down: f32 = (0..v).map(|k| self.c[k * n + i] * err[k]).sum();
                let grad = (h[i] - prior[i]) - top_down;
                h[i] -= self.cfg.infer_rate * grad;
            }
        }
        let eps: Vec<f32> = h.iter().zip(&prior).map(|(a, b)| a - b).collect();
        let state_error = eps.iter().map(|e| e * e).sum::<f32>().sqrt();

        if learn {
            self.logits(&h, &mut logits);
            softmax(&logits, &mut p);
            let lr = self.cfg.lr;
            for k in 0..v {
                let e = (k == sym) as u8 as f32 - p[k];
                for j in 0..n {
                    self.c[k * n + j] += lr * e * h[j];
                }
            }
            for i in 0..n {
                let d = eps[i] * (1.0 - prior[i] * prior[i]) * lr;
                for j in 0..n {
                    self.a[i * n + j] += d * self.h[j];
                }
                if let Some(pv) = self.prev {
                    self.b[i * v + pv] += d;
                }
            }
        }

        self.h = h;
        self.eps = eps;
        self.prev = Some(sym);
        self.prior = prior;
        Step {
            p_actual,
            surprisal: -p_actual.log2(),
            correct: argmax == sym,
            state_error,
        }
    }
}
