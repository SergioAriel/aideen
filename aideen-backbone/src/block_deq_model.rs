//! fixed_point_memory_deq.rs
//!
//! Minimal, self-contained Rust implementation of a DEQ-style next-token core
//! with Fixed-Point Memory (FPM).
//!
//! Important idea:
//! - This is NOT an SSM.
//! - Memory is not updated as `m[t+1] = A m[t] + B x[t]`.
//! - Instead, each token/block solves a joint fixed point:
//!
//!     h* = f(x, h*, r*, u*)
//!     r* = read(memory_bank, h*, x)
//!     u* = write_proposal(x, h*, r*)
//!
//! - The external slow memory bank is updated only after convergence, using u*.
//!
//! This file is intentionally dependency-free except for `rand`, so Codex can
//! adapt it into your AIDEEN repo without pulling in ndarray/tch/etc.
//!
//! Cargo.toml dependency needed:
//!
//! [dependencies]
//! rand = "0.8"

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const EPS: f32 = 1e-8;

#[derive(Clone, Debug)]
pub struct FpmConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_mem: usize,
    pub memory_slots: usize,
    pub max_iter: usize,
    pub tol: f32,
    pub damping: f32,
    pub memory_lr: f32,
    pub write_threshold: f32,
}

impl Default for FpmConfig {
    fn default() -> Self {
        Self {
            vocab_size: 256,
            d_model: 64,
            d_mem: 64,
            memory_slots: 16,
            max_iter: 16,
            tol: 1e-4,
            damping: 0.35,
            memory_lr: 0.02,
            write_threshold: 0.05,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Linear {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut StdRng, scale: f32) -> Self {
        let mut w = vec![0.0; in_dim * out_dim];
        for v in &mut w {
            *v = rng.gen_range(-scale..scale);
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_dim);
        let mut y = self.b.clone();
        for o in 0..self.out_dim {
            let mut acc = self.b[o];
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            y[o] = acc;
        }
        y
    }

    pub fn add_outer_grad(&mut self, x: &[f32], grad_y: &[f32], lr: f32) {
        assert_eq!(x.len(), self.in_dim);
        assert_eq!(grad_y.len(), self.out_dim);
        for o in 0..self.out_dim {
            self.b[o] -= lr * grad_y[o];
            let row = &mut self.w[o * self.in_dim..(o + 1) * self.in_dim];
            for i in 0..self.in_dim {
                row[i] -= lr * grad_y[o] * x[i];
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct FixedPointState {
    pub h: Vec<f32>,      // hidden state used for next-token prediction
    pub read: Vec<f32>,   // memory read vector, solved inside fixed point
    pub write: Vec<f32>,  // memory write proposal, solved inside fixed point
}

impl FixedPointState {
    pub fn zeros(d_model: usize, d_mem: usize) -> Self {
        Self {
            h: vec![0.0; d_model],
            read: vec![0.0; d_mem],
            write: vec![0.0; d_mem],
        }
    }

    pub fn l2_delta(&self, other: &Self) -> f32 {
        let mut s = 0.0;
        let mut n = 0usize;
        for (a, b) in self.h.iter().zip(other.h.iter()) {
            let d = a - b;
            s += d * d;
            n += 1;
        }
        for (a, b) in self.read.iter().zip(other.read.iter()) {
            let d = a - b;
            s += d * d;
            n += 1;
        }
        for (a, b) in self.write.iter().zip(other.write.iter()) {
            let d = a - b;
            s += d * d;
            n += 1;
        }
        (s / n.max(1) as f32).sqrt()
    }

    pub fn damped(&self, next: &Self, beta: f32) -> Self {
        let beta = beta.clamp(0.0, 1.0);
        let one_minus = 1.0 - beta;
        Self {
            h: blend_vec(&self.h, &next.h, one_minus, beta),
            read: blend_vec(&self.read, &next.read, one_minus, beta),
            write: blend_vec(&self.write, &next.write, one_minus, beta),
        }
    }
}

#[derive(Clone, Debug)]
pub struct StepOutput {
    pub logits: Vec<f32>,
    pub state: FixedPointState,
    pub iterations: usize,
    pub residual: f32,
    pub memory_write_norm: f32,
}

#[derive(Clone, Debug)]
pub struct FixedPointMemoryDeq {
    cfg: FpmConfig,

    // token embedding table: vocab_size x d_model
    embedding: Vec<f32>,

    // Slow external memory bank: memory_slots x d_mem.
    // This is not an SSM state. It is only read during the fixed-point solve
    // and updated after convergence.
    memory_bank: Vec<f32>,

    // Fixed point maps.
    x_to_h: Linear,
    h_to_h: Linear,
    read_to_h: Linear,

    h_to_query: Linear,
    x_to_query: Linear,

    h_to_write: Linear,
    x_to_write: Linear,
    read_to_write: Linear,

    // Output head.
    h_to_logits: Linear,
}

impl FixedPointMemoryDeq {
    pub fn new(cfg: FpmConfig, seed: u64) -> Self {
        assert!(cfg.vocab_size > 1);
        assert!(cfg.d_model > 0);
        assert!(cfg.d_mem > 0);
        assert!(cfg.memory_slots > 0);

        let mut rng = StdRng::seed_from_u64(seed);
        let emb_scale = 1.0 / (cfg.d_model as f32).sqrt();
        let lin_scale = 1.0 / (cfg.d_model.max(cfg.d_mem) as f32).sqrt();

        let mut embedding = vec![0.0; cfg.vocab_size * cfg.d_model];
        for v in &mut embedding {
            *v = rng.gen_range(-emb_scale..emb_scale);
        }

        let mut memory_bank = vec![0.0; cfg.memory_slots * cfg.d_mem];
        for v in &mut memory_bank {
            *v = rng.gen_range(-0.01..0.01);
        }

        Self {
            x_to_h: Linear::new(cfg.d_model, cfg.d_model, &mut rng, lin_scale),
            h_to_h: Linear::new(cfg.d_model, cfg.d_model, &mut rng, lin_scale),
            read_to_h: Linear::new(cfg.d_mem, cfg.d_model, &mut rng, lin_scale),

            h_to_query: Linear::new(cfg.d_model, cfg.d_mem, &mut rng, lin_scale),
            x_to_query: Linear::new(cfg.d_model, cfg.d_mem, &mut rng, lin_scale),

            h_to_write: Linear::new(cfg.d_model, cfg.d_mem, &mut rng, lin_scale),
            x_to_write: Linear::new(cfg.d_model, cfg.d_mem, &mut rng, lin_scale),
            read_to_write: Linear::new(cfg.d_mem, cfg.d_mem, &mut rng, lin_scale),

            h_to_logits: Linear::new(cfg.d_model, cfg.vocab_size, &mut rng, lin_scale),

            embedding,
            memory_bank,
            cfg,
        }
    }

    pub fn config(&self) -> &FpmConfig {
        &self.cfg
    }

    pub fn memory_bank(&self) -> &[f32] {
        &self.memory_bank
    }

    pub fn step(&mut self, token_id: usize, prev: Option<&FixedPointState>, write_memory: bool) -> StepOutput {
        let x = self.embed(token_id);
        let mut z = match prev {
            Some(s) => s.clone(),
            None => FixedPointState::zeros(self.cfg.d_model, self.cfg.d_mem),
        };

        let mut residual = f32::INFINITY;
        let mut iterations = 0usize;

        for iter in 0..self.cfg.max_iter {
            let next = self.fixed_point_map(&x, &z);
            let damped = z.damped(&next, self.cfg.damping);
            residual = damped.l2_delta(&z);
            z = damped;
            iterations = iter + 1;

            if residual <= self.cfg.tol {
                break;
            }
        }

        let logits = self.h_to_logits.forward(&z.h);
        let write_norm = l2_norm(&z.write);

        if write_memory && write_norm >= self.cfg.write_threshold {
            self.commit_memory_write(&z);
        }

        StepOutput {
            logits,
            state: z,
            iterations,
            residual,
            memory_write_norm: write_norm,
        }
    }

    fn fixed_point_map(&self, x: &[f32], z: &FixedPointState) -> FixedPointState {
        let query = self.make_query(x, &z.h);
        let read = self.memory_read(&query);

        let mut h_next = self.x_to_h.forward(x);
        add_inplace(&mut h_next, &self.h_to_h.forward(&z.h));
        add_inplace(&mut h_next, &self.read_to_h.forward(&read));
        tanh_inplace(&mut h_next);

        let mut write_next = self.x_to_write.forward(x);
        add_inplace(&mut write_next, &self.h_to_write.forward(&h_next));
        add_inplace(&mut write_next, &self.read_to_write.forward(&read));
        tanh_inplace(&mut write_next);

        FixedPointState {
            h: h_next,
            read,
            write: write_next,
        }
    }

    fn make_query(&self, x: &[f32], h: &[f32]) -> Vec<f32> {
        let mut q = self.x_to_query.forward(x);
        add_inplace(&mut q, &self.h_to_query.forward(h));
        tanh_inplace(&mut q);
        normalize_inplace(&mut q);
        q
    }

    fn memory_read(&self, query: &[f32]) -> Vec<f32> {
        let slots = self.cfg.memory_slots;
        let d_mem = self.cfg.d_mem;

        let mut scores = vec![0.0; slots];
        for s in 0..slots {
            let mem = &self.memory_bank[s * d_mem..(s + 1) * d_mem];
            scores[s] = dot(query, mem) / (d_mem as f32).sqrt();
        }
        softmax_inplace(&mut scores);

        let mut read = vec![0.0; d_mem];
        for s in 0..slots {
            let mem = &self.memory_bank[s * d_mem..(s + 1) * d_mem];
            let a = scores[s];
            for i in 0..d_mem {
                read[i] += a * mem[i];
            }
        }
        read
    }

    fn commit_memory_write(&mut self, z: &FixedPointState) {
        let d_mem = self.cfg.d_mem;
        let slots = self.cfg.memory_slots;
        let lr = self.cfg.memory_lr.clamp(0.0, 1.0);

        let mut write = z.write.clone();
        normalize_inplace(&mut write);

        // Replace/update the most similar slot. This is deliberately simple:
        // memory remains slow, but the write vector itself came from the fixed point.
        let mut best_slot = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for s in 0..slots {
            let mem = &self.memory_bank[s * d_mem..(s + 1) * d_mem];
            let score = cosine(&write, mem);
            if score > best_score {
                best_score = score;
                best_slot = s;
            }
        }

        let mem = &mut self.memory_bank[best_slot * d_mem..(best_slot + 1) * d_mem];
        for i in 0..d_mem {
            mem[i] = (1.0 - lr) * mem[i] + lr * write[i];
        }
        normalize_inplace(mem);
    }

    fn embed(&self, token_id: usize) -> &[f32] {
        assert!(token_id < self.cfg.vocab_size);
        let d = self.cfg.d_model;
        &self.embedding[token_id * d..(token_id + 1) * d]
    }

    /// Tiny training helper for the output head only.
    ///
    /// This exists so the file is runnable and testable. In AIDEEN, you should
    /// replace this with your real backward path / optimizer.
    pub fn train_output_head_only(&mut self, h: &[f32], target_token: usize, lr: f32) -> f32 {
        let logits = self.h_to_logits.forward(h);
        let probs = softmax(&logits);
        let loss = -probs[target_token].max(EPS).ln();

        let mut grad = probs;
        grad[target_token] -= 1.0;
        self.h_to_logits.add_outer_grad(h, &grad, lr);

        loss
    }
}

pub fn run_next_token_demo() {
    let cfg = FpmConfig {
        vocab_size: 64,
        d_model: 32,
        d_mem: 32,
        memory_slots: 16,
        max_iter: 16,
        tol: 1e-4,
        damping: 0.35,
        memory_lr: 0.02,
        write_threshold: 0.05,
    };

    let mut model = FixedPointMemoryDeq::new(cfg, 42);

    // Toy token stream. Replace with tokenizer ids from tinyshakespeare or your loader.
    let tokens: Vec<usize> = (0..512).map(|i| (i * 13 + i / 7) % 64).collect();

    let mut prev_state: Option<FixedPointState> = None;
    let mut total_loss = 0.0;
    let mut count = 0usize;

    for t in 0..tokens.len() - 1 {
        let out = model.step(tokens[t], prev_state.as_ref(), true);
        let loss = model.train_output_head_only(&out.state.h, tokens[t + 1], 0.05);
        total_loss += loss;
        count += 1;
        prev_state = Some(out.state);

        if t % 50 == 0 {
            println!(
                "step={} loss={:.4} avg_loss={:.4} residual={:.6} iters={} write_norm={:.4}",
                t,
                loss,
                total_loss / count as f32,
                out.residual,
                out.iterations,
                out.memory_write_norm
            );
        }
    }

    let avg = total_loss / count as f32;
    println!("summary avg_loss={:.4} ppl_proxy={:.4}", avg, avg.exp());
}

fn main() {
    run_next_token_demo();
}

fn blend_vec(a: &[f32], b: &[f32], wa: f32, wb: f32) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| wa * x + wb * y).collect()
}

fn add_inplace(a: &mut [f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b.iter()) {
        *x += *y;
    }
}

fn tanh_inplace(x: &mut [f32]) {
    for v in x {
        *v = v.tanh();
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn l2_norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn normalize_inplace(x: &mut [f32]) {
    let n = l2_norm(x).max(EPS);
    for v in x {
        *v /= n;
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b) / (l2_norm(a).max(EPS) * l2_norm(b).max(EPS))
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut out = logits.to_vec();
    softmax_inplace(&mut out);
    out
}

fn softmax_inplace(x: &mut [f32]) {
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let denom = sum.max(EPS);
    for v in x.iter_mut() {
        *v /= denom;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_point_step_runs() {
        let cfg = FpmConfig {
            vocab_size: 16,
            d_model: 8,
            d_mem: 8,
            memory_slots: 4,
            max_iter: 8,
            tol: 1e-4,
            damping: 0.5,
            memory_lr: 0.05,
            write_threshold: 0.0,
        };
        let mut model = FixedPointMemoryDeq::new(cfg, 1);
        let out = model.step(3, None, true);
        assert_eq!(out.logits.len(), 16);
        assert_eq!(out.state.h.len(), 8);
        assert_eq!(out.state.read.len(), 8);
        assert_eq!(out.state.write.len(), 8);
        assert!(out.iterations >= 1);
        assert!(out.residual.is_finite());
    }
}
