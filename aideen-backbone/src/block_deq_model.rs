use std::cmp::Ordering;

use aideen_core::state::ArchitectureConfig;

const DEFAULT_PROJECTION_RANK: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor2 {
    pub b: usize,
    pub d: usize,
    pub data: Vec<f32>,
}

impl Tensor2 {
    pub fn zeros(b: usize, d: usize) -> Self {
        Self {
            b,
            d,
            data: vec![0.0; b * d],
        }
    }

    pub fn from_fn(b: usize, d: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        let mut out = Self::zeros(b, d);
        for bi in 0..b {
            for di in 0..d {
                out.set(bi, di, f(bi, di));
            }
        }
        out
    }

    pub fn get(&self, b: usize, d: usize) -> f32 {
        self.data[b * self.d + d]
    }

    pub fn set(&mut self, b: usize, d: usize, value: f32) {
        self.data[b * self.d + d] = value;
    }

    pub fn row(&self, b: usize) -> Vec<f32> {
        let start = b * self.d;
        self.data[start..start + self.d].to_vec()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor3 {
    pub b: usize,
    pub k: usize,
    pub d: usize,
    pub data: Vec<f32>,
}

impl Tensor3 {
    pub fn zeros(b: usize, k: usize, d: usize) -> Self {
        Self {
            b,
            k,
            d,
            data: vec![0.0; b * k * d],
        }
    }

    pub fn from_fn(
        b: usize,
        k: usize,
        d: usize,
        mut f: impl FnMut(usize, usize, usize) -> f32,
    ) -> Self {
        let mut out = Self::zeros(b, k, d);
        for bi in 0..b {
            for ti in 0..k {
                for di in 0..d {
                    out.set(bi, ti, di, f(bi, ti, di));
                }
            }
        }
        out
    }

    pub fn get(&self, b: usize, k: usize, d: usize) -> f32 {
        self.data[(b * self.k + k) * self.d + d]
    }

    pub fn set(&mut self, b: usize, k: usize, d: usize, value: f32) {
        self.data[(b * self.k + k) * self.d + d] = value;
    }

    pub fn row(&self, b: usize, k: usize) -> Vec<f32> {
        let start = (b * self.k + k) * self.d;
        self.data[start..start + self.d].to_vec()
    }

    pub fn write_row(&mut self, b: usize, k: usize, row: &[f32]) {
        let start = (b * self.k + k) * self.d;
        self.data[start..start + self.d].copy_from_slice(row);
    }

    pub fn last_position(&self) -> Tensor2 {
        Tensor2::from_fn(self.b, self.d, |bi, di| self.get(bi, self.k - 1, di))
    }

    pub fn mean_positions(&self) -> Tensor2 {
        Tensor2::from_fn(self.b, self.d, |bi, di| {
            let mut acc = 0.0;
            for pi in 0..self.k {
                acc += self.get(bi, pi, di);
            }
            acc / self.k.max(1) as f32
        })
    }

    fn add_scaled(&self, other: &Self, scale: f32) -> Self {
        assert_same_3d(self, other);
        Self {
            b: self.b,
            k: self.k,
            d: self.d,
            data: self
                .data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a + scale * b)
                .collect(),
        }
    }

    fn residual_rms(&self, other: &Self) -> f32 {
        assert_same_3d(self, other);
        let mut ss = 0.0;
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            let diff = a - b;
            ss += diff * diff;
        }
        (ss / self.data.len().max(1) as f32).sqrt()
    }
}

#[derive(Clone, Debug, Default)]
pub struct ProjectionDiagnostics {
    pub projected_query_similarity: f32,
    pub projected_key_similarity: f32,
    pub projected_value_rms: f32,
}

#[derive(Clone, Debug, Default)]
pub struct RoutingDiagnostics {
    pub mean_routing_entropy: f32,
    pub slot_utilization: Vec<f32>,
    pub max_slot_collapse_ratio: f32,
    pub attention_sharpness: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RetrievalStats {
    pub mean_similarity: f32,
}

#[derive(Clone, Debug)]
pub struct BlockDeqOutput {
    pub z_star: Tensor3,
    pub iterations: usize,
    pub residual: f32,
}

#[derive(Clone, Debug)]
pub struct ModelBlockOutput {
    pub logits: Tensor3,
    pub h_curr: Tensor2,
    pub x: Tensor3,
    pub query: Tensor3,
    pub r_fast: Tensor3,
    pub r_fpm: Tensor3,
    pub memory: Tensor3,
    pub z_star: Tensor3,
    pub solve_x: Tensor3,
    pub solve_memory: Tensor3,
    pub solve_z: Tensor3,
    pub conditioned_state: Tensor3,
    pub deq_iterations: usize,
    pub deq_residual: f32,
    pub fast_gate_mean: f32,
    pub fpm_gate_mean: f32,
    pub fast_retrieval_similarity: f32,
    pub fpm_retrieval_similarity: f32,
    pub projection_diagnostics: ProjectionDiagnostics,
    pub routing_diagnostics: RoutingDiagnostics,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeqFieldMode {
    Block,
    Slots,
}

impl DeqFieldMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "slot" | "slots" => Self::Slots,
            _ => Self::Block,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Slots => "slots",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FastValueMode {
    Z,
    DeltaH,
    ZDelta,
    ZDeltaError,
}

impl FastValueMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "z" | "z_star" => Self::Z,
            "delta" | "delta_h" | "dh" => Self::DeltaH,
            "z_delta" | "zdh" => Self::ZDelta,
            _ => Self::ZDeltaError,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Z => "z",
            Self::DeltaH => "delta_h",
            Self::ZDelta => "z_delta",
            Self::ZDeltaError => "z_delta_error",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeqMixerMode {
    AvgCausal,
    DepthwiseConv,
    GatedScan,
}

impl DeqMixerMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "avg" | "avgcausal" => Self::AvgCausal,
            "scan" | "gatedscan" => Self::GatedScan,
            _ => Self::DepthwiseConv,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AvgCausal => "avg",
            Self::DepthwiseConv => "conv",
            Self::GatedScan => "scan",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FpmMode {
    PrototypeKv,
    OperatorLowRank,
}

impl FpmMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "proto" | "prototype" | "kv" => Self::PrototypeKv,
            _ => Self::OperatorLowRank,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PrototypeKv => "proto",
            Self::OperatorLowRank => "operator",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlockTrainConfig {
    pub field_mode: DeqFieldMode,
    pub slot_count: usize,
    pub projection_rank: usize,
    pub mixer_mode: DeqMixerMode,
    pub fpm_mode: FpmMode,
    pub use_memory: bool,
    pub use_fpm_memory: bool,
    pub train_decoder: bool,
    pub train_embedding: bool,
    pub train_deq_transition: bool,
    pub train_state_update: bool,
    pub train_memory_projection: bool,
    pub train_slot_router: bool,
    pub train_cross_read: bool,
    pub train_fpm_operator: bool,
    pub decoder_lr: f32,
    pub embed_lr: f32,
    pub deq_lr: f32,
    pub state_lr: f32,
    pub memory_projection_lr: f32,
    pub router_lr: f32,
    pub cross_read_lr: f32,
    pub fpm_operator_lr: f32,
    pub gate_lr: f32,
    pub memory_warmup_writes: usize,
    pub memory_write_min_utility: f32,
    pub memory_retrieval_top_k: usize,
    pub memory_retrieval_min_cosine: f32,
    pub memory_loss_weight_projection: f32,
    pub memory_loss_weight_retrieval: f32,
    pub memory_loss_weight_fused: f32,
    pub fpm_min_usage: f32,
    pub fpm_min_utility: f32,
    pub fpm_min_stability: f32,
    pub fpm_consolidate_every: usize,
    pub value_mode: FastValueMode,
    pub consolidate_fpm: bool,
}

impl Default for BlockTrainConfig {
    fn default() -> Self {
        Self {
            field_mode: DeqFieldMode::Block,
            slot_count: 1,
            projection_rank: DEFAULT_PROJECTION_RANK,
            mixer_mode: DeqMixerMode::DepthwiseConv,
            fpm_mode: FpmMode::OperatorLowRank,
            use_memory: false,
            use_fpm_memory: false,
            train_decoder: true,
            train_embedding: true,
            train_deq_transition: true,
            train_state_update: true,
            train_memory_projection: true,
            train_slot_router: true,
            train_cross_read: true,
            train_fpm_operator: true,
            decoder_lr: 0.25,
            embed_lr: 0.05,
            deq_lr: 0.01,
            state_lr: 0.05,
            memory_projection_lr: 0.01,
            router_lr: 0.01,
            cross_read_lr: 0.01,
            fpm_operator_lr: 0.01,
            gate_lr: 0.2,
            memory_warmup_writes: 1,
            memory_write_min_utility: 0.0,
            memory_retrieval_top_k: 1,
            memory_retrieval_min_cosine: 0.0,
            memory_loss_weight_projection: 1.0,
            memory_loss_weight_retrieval: 1.0,
            memory_loss_weight_fused: 1.0,
            fpm_min_usage: 1.0,
            fpm_min_utility: 1.0e-6,
            fpm_min_stability: 0.0,
            fpm_consolidate_every: 2,
            value_mode: FastValueMode::DeltaH,
            consolidate_fpm: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlockTrainMetrics {
    pub loss_pre: f32,
    pub loss_train: f32,
    pub loss_post: f32,
    pub memory_utility: f32,
    pub memory_written: bool,
    pub fast_entries: usize,
    pub fpm_prototypes: usize,
    pub fast_usage_mean: f32,
    pub fast_utility_mean: f32,
    pub fast_key_similarity_mean: f32,
    pub fpm_usage_mean: f32,
    pub fpm_stability_mean: f32,
    pub transition_consistency_loss: f32,
    pub fast_gate_bias: f32,
    pub fpm_gate_bias: f32,
    pub fast_retrieval_similarity: f32,
    pub fpm_retrieval_similarity: f32,
    pub deq_iterations_without_memory: usize,
    pub deq_residual_without_memory: f32,
    pub deq_iteration_delta: isize,
    pub deq_residual_delta: f32,
    pub deq_iterations: usize,
    pub deq_residual: f32,
    pub fast_gate_mean: f32,
    pub fpm_gate_mean: f32,
    pub h_rms: f32,
    pub grad_z_rms: f32,
    pub embed_grad_rms: f32,
    pub deq_residual_loss: f32,
    pub state_update_loss: f32,
    pub memory_projection_loss: f32,
    pub fast_retrieval_loss: f32,
    pub fpm_retrieval_loss: f32,
    pub fused_memory_loss: f32,
    pub projected_query_similarity: f32,
    pub projected_key_similarity: f32,
    pub projected_value_rms: f32,
    pub routing_entropy: f32,
    pub slot_utilization: Vec<f32>,
    pub slot_collapse_ratio: f32,
    pub cross_read_sharpness: f32,
}

#[derive(Clone, Debug)]
pub struct BlockTrainStepOutput {
    pub h_curr: Tensor2,
    pub metrics: BlockTrainMetrics,
}

#[derive(Clone, Debug)]
pub struct TokenEmbedding {
    vocab_size: usize,
    d_model: usize,
    table: Vec<f32>,
}

impl TokenEmbedding {
    pub fn new(vocab_size: usize, d_model: usize) -> Self {
        let mut table = vec![0.0; vocab_size.max(1) * d_model];
        for tok in 0..vocab_size.max(1) {
            for d in 0..d_model {
                let phase = ((tok + 1) * (d + 3)) as f32 * 0.017;
                table[tok * d_model + d] = phase.sin() * 0.1;
            }
        }
        Self {
            vocab_size,
            d_model,
            table,
        }
    }

    pub fn forward(&self, tokens: &[u32], batch: usize, block_len: usize) -> Tensor3 {
        assert_eq!(tokens.len(), batch * block_len);
        Tensor3::from_fn(batch, block_len, self.d_model, |b, k, d| {
            let tok = tokens[b * block_len + k] as usize % self.vocab_size.max(1);
            self.table[tok * self.d_model + d]
        })
    }

    pub fn train_straight_through(&mut self, tokens: &[u32], grad_x: &Tensor3, lr: f32) -> f32 {
        assert_eq!(tokens.len(), grad_x.b * grad_x.k);
        let mut grad = vec![0.0; self.table.len()];
        let mut counts = vec![0.0f32; self.vocab_size.max(1)];
        let mut grad_rms = 0.0;
        for bi in 0..grad_x.b {
            for ti in 0..grad_x.k {
                let tok = tokens[bi * grad_x.k + ti] as usize % self.vocab_size.max(1);
                counts[tok] += 1.0;
                for di in 0..self.d_model {
                    let g = grad_x.get(bi, ti, di);
                    grad[tok * self.d_model + di] += g;
                    grad_rms += g * g;
                }
            }
        }
        for tok in 0..self.vocab_size.max(1) {
            let inv = 1.0 / counts[tok].max(1.0);
            for di in 0..self.d_model {
                let idx = tok * self.d_model + di;
                self.table[idx] -= lr * (grad[idx] * inv).clamp(-1.0, 1.0);
            }
        }
        (grad_rms / grad_x.data.len().max(1) as f32).sqrt()
    }
}

#[derive(Clone, Debug)]
pub struct LowRankLinear {
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
    bias: Vec<f32>,
}

impl LowRankLinear {
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, seed: f32) -> Self {
        let rank = rank.max(1).min(in_dim.max(out_dim).max(1));
        let mut w_up = vec![0.0; in_dim * rank];
        let mut w_down = vec![0.0; rank * out_dim];
        for i in 0..in_dim {
            for r in 0..rank {
                w_up[i * rank + r] =
                    ((((i + 1) * (r + 3)) as f32) * 0.013 + seed).sin() / (in_dim as f32).sqrt();
            }
        }
        for r in 0..rank {
            for o in 0..out_dim {
                w_down[r * out_dim + o] =
                    ((((r + 2) * (o + 5)) as f32) * 0.011 + seed).cos() / (rank as f32).sqrt();
            }
        }
        Self {
            in_dim,
            out_dim,
            rank,
            w_up,
            w_down,
            bias: vec![0.0; out_dim],
        }
    }

    pub fn forward_vec(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.in_dim);
        let mut hidden = vec![0.0; self.rank];
        for (i, &x) in input.iter().enumerate() {
            for (r, hidden_r) in hidden.iter_mut().enumerate().take(self.rank) {
                *hidden_r += x * self.w_up[i * self.rank + r];
            }
        }
        let mut out = self.bias.clone();
        for (r, &hidden_r) in hidden.iter().enumerate().take(self.rank) {
            for (o, out_o) in out.iter_mut().enumerate().take(self.out_dim) {
                *out_o += hidden_r * self.w_down[r * self.out_dim + o];
            }
        }
        out
    }

    pub fn forward_tensor2(&self, input: &Tensor2) -> Tensor2 {
        assert_eq!(input.d, self.in_dim);
        let mut out = Tensor2::zeros(input.b, self.out_dim);
        for bi in 0..input.b {
            let row = self.forward_vec(&input.row(bi));
            for (o, &value) in row.iter().enumerate().take(self.out_dim) {
                out.set(bi, o, value);
            }
        }
        out
    }

    pub fn forward_tensor3(&self, input: &Tensor3) -> Tensor3 {
        assert_eq!(input.d, self.in_dim);
        let mut out = Tensor3::zeros(input.b, input.k, self.out_dim);
        for bi in 0..input.b {
            for ti in 0..input.k {
                let row = self.forward_vec(&input.row(bi, ti));
                out.write_row(bi, ti, &row);
            }
        }
        out
    }

    pub fn train_batch_mse(&mut self, inputs: &[Vec<f32>], targets: &[Vec<f32>], lr: f32) -> f32 {
        assert_eq!(inputs.len(), targets.len());
        if inputs.is_empty() {
            return 0.0;
        }
        let mut grad_up = vec![0.0; self.w_up.len()];
        let mut grad_down = vec![0.0; self.w_down.len()];
        let mut grad_bias = vec![0.0; self.bias.len()];
        let mut loss = 0.0;
        let mut count = 0usize;
        for (input, target) in inputs.iter().zip(targets.iter()) {
            assert_eq!(input.len(), self.in_dim);
            assert_eq!(target.len(), self.out_dim);
            let mut hidden = vec![0.0; self.rank];
            for (i, &x) in input.iter().enumerate() {
                for (r, hidden_r) in hidden.iter_mut().enumerate().take(self.rank) {
                    *hidden_r += x * self.w_up[i * self.rank + r];
                }
            }
            let mut out = self.bias.clone();
            for (r, &hidden_r) in hidden.iter().enumerate().take(self.rank) {
                for (o, out_o) in out.iter_mut().enumerate().take(self.out_dim) {
                    *out_o += hidden_r * self.w_down[r * self.out_dim + o];
                }
            }
            let mut grad_hidden = vec![0.0; self.rank];
            for (o, (&out_o, &target_o)) in out.iter().zip(target.iter()).enumerate() {
                let diff = out_o - target_o;
                loss += diff * diff;
                let grad_out = 2.0 * diff / self.out_dim.max(1) as f32;
                grad_bias[o] += grad_out;
                for (r, grad_hidden_r) in grad_hidden.iter_mut().enumerate().take(self.rank) {
                    grad_down[r * self.out_dim + o] += hidden[r] * grad_out;
                    *grad_hidden_r += self.w_down[r * self.out_dim + o] * grad_out;
                }
                count += 1;
            }
            for (i, &x) in input.iter().enumerate() {
                for (r, &grad_hidden_r) in grad_hidden.iter().enumerate().take(self.rank) {
                    grad_up[i * self.rank + r] += x * grad_hidden_r;
                }
            }
        }
        let inv = 1.0 / inputs.len().max(1) as f32;
        for (w, g) in self.w_up.iter_mut().zip(grad_up.iter()) {
            *w -= lr * (g * inv).clamp(-1.0, 1.0);
        }
        for (w, g) in self.w_down.iter_mut().zip(grad_down.iter()) {
            *w -= lr * (g * inv).clamp(-1.0, 1.0);
        }
        for (b, g) in self.bias.iter_mut().zip(grad_bias.iter()) {
            *b -= lr * (g * inv).clamp(-1.0, 1.0);
        }
        loss / count.max(1) as f32
    }
}

#[derive(Clone, Debug)]
pub struct MemoryProjection {
    wq_x: LowRankLinear,
    wq_h: LowRankLinear,
    wk_h: LowRankLinear,
    wk_x: LowRankLinear,
    wk_z: LowRankLinear,
    wv_z: LowRankLinear,
    wv_delta_h: LowRankLinear,
    wv_delta_z: LowRankLinear,
}

#[derive(Clone, Debug)]
pub struct ProjectedMemoryEntries {
    pub queries: Tensor3,
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    pub conditions: Vec<Vec<f32>>,
    pub diagnostics: ProjectionDiagnostics,
}

impl MemoryProjection {
    pub fn new(d_model: usize, rank: usize) -> Self {
        Self {
            wq_x: LowRankLinear::new(d_model, d_model, rank, 0.1),
            wq_h: LowRankLinear::new(d_model, d_model, rank, 0.2),
            wk_h: LowRankLinear::new(d_model, d_model, rank, 0.3),
            wk_x: LowRankLinear::new(d_model, d_model, rank, 0.4),
            wk_z: LowRankLinear::new(d_model, d_model, rank, 0.5),
            wv_z: LowRankLinear::new(d_model, d_model, rank, 0.6),
            wv_delta_h: LowRankLinear::new(d_model, d_model, rank, 0.7),
            wv_delta_z: LowRankLinear::new(d_model, d_model, rank, 0.8),
        }
    }

    pub fn query(&self, x: &Tensor3, h_prev: &Tensor2) -> Tensor3 {
        let q_x = self.wq_x.forward_tensor3(x);
        let q_h = self.wq_h.forward_tensor2(h_prev);
        Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
            q_x.get(bi, ti, di) + q_h.get(bi, di)
        })
    }

    pub fn project_entries(
        &self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
    ) -> ProjectedMemoryEntries {
        let queries = self.query(x, h_prev);
        let mut keys = Vec::with_capacity(x.b * x.k);
        let mut values = Vec::with_capacity(x.b * x.k);
        let mut conditions = Vec::with_capacity(x.b * x.k);
        let mut q_sim = 0.0;
        let mut k_sim = 0.0;
        let mut value_rms = 0.0;
        let mut n = 0usize;
        for bi in 0..x.b {
            let hp = h_prev.row(bi);
            let hc = h_curr.row(bi);
            let delta_h = vector_sub(&hc, &hp);
            let hp_proj = self.wk_h.forward_vec(&hp);
            let q_h = self.wq_h.forward_vec(&hp);
            let dh_proj = self.wv_delta_h.forward_vec(&delta_h);
            for ti in 0..x.k {
                let x_row = x.row(bi, ti);
                let z_row = z_star.row(bi, ti);
                let delta_z = vector_sub(&z_row, &x_row);
                let q = vector_add(&self.wq_x.forward_vec(&x_row), &q_h);
                let k = normalized(vector_add3(
                    &hp_proj,
                    &self.wk_x.forward_vec(&x_row),
                    &self.wk_z.forward_vec(&z_row),
                ));
                let v = vector_add3(
                    &self.wv_z.forward_vec(&z_row),
                    &dh_proj,
                    &self.wv_delta_z.forward_vec(&delta_z),
                );
                let cond = normalized(vector_add3(&hp, &x_row, &z_row));
                q_sim += cosine(&normalized(q.clone()), &cond);
                k_sim += cosine(&k, &cond);
                value_rms += rms(&v);
                n += 1;
                keys.push(k);
                values.push(v);
                conditions.push(cond);
            }
        }
        ProjectedMemoryEntries {
            queries,
            keys,
            values,
            conditions,
            diagnostics: ProjectionDiagnostics {
                projected_query_similarity: q_sim / n.max(1) as f32,
                projected_key_similarity: k_sim / n.max(1) as f32,
                projected_value_rms: value_rms / n.max(1) as f32,
            },
        }
    }

    pub fn transition_loss(
        &self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
    ) -> f32 {
        let projected = self.project_entries(x, h_prev, z_star, h_curr);
        let mut ss = 0.0;
        let mut n = 0usize;
        for bi in 0..x.b {
            let expected = vector_sub(&h_curr.row(bi), &h_prev.row(bi));
            for ti in 0..x.k {
                let entry = bi * x.k + ti;
                for (v, e) in projected.values[entry].iter().zip(expected.iter()) {
                    let diff = v - e;
                    ss += diff * diff;
                    n += 1;
                }
            }
        }
        ss / n.max(1) as f32
    }

    pub fn train_transition_loss(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
        lr: f32,
    ) -> f32 {
        let mut q_inputs = Vec::with_capacity(x.b * x.k);
        let mut q_targets = Vec::with_capacity(x.b * x.k);
        let mut k_h_inputs = Vec::with_capacity(x.b * x.k);
        let mut k_x_inputs = Vec::with_capacity(x.b * x.k);
        let mut k_z_inputs = Vec::with_capacity(x.b * x.k);
        let mut k_targets = Vec::with_capacity(x.b * x.k);
        let mut v_z_inputs = Vec::with_capacity(x.b * x.k);
        let mut v_dh_inputs = Vec::with_capacity(x.b * x.k);
        let mut v_dz_inputs = Vec::with_capacity(x.b * x.k);
        let mut v_targets = Vec::with_capacity(x.b * x.k);
        for bi in 0..x.b {
            let hp = h_prev.row(bi);
            let hc = h_curr.row(bi);
            let delta_h = vector_sub(&hc, &hp);
            for ti in 0..x.k {
                let x_row = x.row(bi, ti);
                let z_row = z_star.row(bi, ti);
                let delta_z = vector_sub(&z_row, &x_row);
                let cond = normalized(vector_add3(&hp, &x_row, &z_row));
                q_inputs.push(x_row.clone());
                q_targets.push(cond.clone());
                k_h_inputs.push(hp.clone());
                k_x_inputs.push(x_row.clone());
                k_z_inputs.push(z_row.clone());
                k_targets.push(cond);
                v_z_inputs.push(z_row);
                v_dh_inputs.push(delta_h.clone());
                v_dz_inputs.push(delta_z);
                v_targets.push(delta_h.clone());
            }
        }
        let q_loss = self.wq_x.train_batch_mse(&q_inputs, &q_targets, lr)
            + self.wq_h.train_batch_mse(&k_h_inputs, &q_targets, lr);
        let k_loss = self.wk_h.train_batch_mse(&k_h_inputs, &k_targets, lr)
            + self.wk_x.train_batch_mse(&k_x_inputs, &k_targets, lr)
            + self.wk_z.train_batch_mse(&k_z_inputs, &k_targets, lr);
        let v_loss = self.wv_z.train_batch_mse(&v_z_inputs, &v_targets, lr)
            + self
                .wv_delta_h
                .train_batch_mse(&v_dh_inputs, &v_targets, lr)
            + self
                .wv_delta_z
                .train_batch_mse(&v_dz_inputs, &v_targets, lr);
        (q_loss + k_loss + v_loss) / 8.0
    }
}

#[derive(Clone, Debug)]
struct FastMemoryMeta {
    age: f32,
    usage_count: f32,
    last_used_step: usize,
    surprise: f32,
    loss_improvement: f32,
    stability: f32,
}

#[derive(Clone, Debug)]
pub struct FastAssociativeMemory {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    contexts: Vec<Vec<f32>>,
    meta: Vec<FastMemoryMeta>,
    max_entries: usize,
    d_model: usize,
}

impl FastAssociativeMemory {
    pub fn new(max_entries: usize, d_model: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            contexts: Vec::new(),
            meta: Vec::new(),
            max_entries,
            d_model,
        }
    }

    pub fn retrieve(&self, query: &Tensor3, top_k: usize, min_cosine: f32) -> Tensor3 {
        retrieve_latent_bank(
            query,
            &self.keys,
            &self.values,
            self.d_model,
            top_k,
            min_cosine,
        )
        .0
    }

    pub fn retrieve_and_touch(
        &mut self,
        query: &Tensor3,
        step: usize,
        top_k: usize,
        min_cosine: f32,
    ) -> (Tensor3, RetrievalStats) {
        let (out, used, stats) = retrieve_latent_bank_with_indices(
            query,
            &self.keys,
            &self.values,
            self.d_model,
            top_k,
            min_cosine,
        );
        for idx in used {
            if let Some(meta) = self.meta.get_mut(idx) {
                meta.usage_count += 1.0;
                meta.last_used_step = step;
            }
        }
        (out, stats)
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn write_from_block(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
    ) {
        self.write_from_block_with_score(
            x,
            h_prev,
            z_star,
            h_curr,
            0.0,
            0.0,
            0,
            FastValueMode::DeltaH,
        );
    }

    pub fn write_from_block_with_score(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
        surprise: f32,
        loss_improvement: f32,
        step: usize,
        value_mode: FastValueMode,
    ) {
        for bi in 0..x.b {
            let hp = h_prev.row(bi);
            let hc = h_curr.row(bi);
            let delta_h = vector_sub(&hc, &hp);
            for ti in 0..x.k {
                let x_row = x.row(bi, ti);
                let z_row = z_star.row(bi, ti);
                let delta_z = vector_sub(&z_row, &x_row);
                let key = normalized(vector_add3(
                    &vector_scale(&hp, 0.5),
                    &vector_scale(&x_row, 0.25),
                    &vector_scale(&z_row, 0.25),
                ));
                let value = match value_mode {
                    FastValueMode::Z => z_row.clone(),
                    FastValueMode::DeltaH => delta_h.clone(),
                    FastValueMode::ZDelta => {
                        vector_add(&vector_scale(&z_row, 0.55), &vector_scale(&delta_h, 0.45))
                    }
                    FastValueMode::ZDeltaError => vector_add3(
                        &vector_scale(&z_row, 0.45),
                        &vector_scale(&delta_h, 0.35),
                        &vector_scale(&delta_z, 0.20),
                    ),
                };
                self.push_entry(key.clone(), value, key, surprise, loss_improvement, step);
            }
        }
        self.evict_to_capacity(step);
    }

    pub fn write_projected_entries(
        &mut self,
        keys: Vec<Vec<f32>>,
        values: Vec<Vec<f32>>,
        surprise: f32,
        loss_improvement: f32,
        step: usize,
    ) {
        let conditions = keys.clone();
        self.write_projected_entries_with_context(
            keys,
            values,
            conditions,
            surprise,
            loss_improvement,
            step,
        );
    }

    pub fn write_projected_entries_with_context(
        &mut self,
        keys: Vec<Vec<f32>>,
        values: Vec<Vec<f32>>,
        conditions: Vec<Vec<f32>>,
        surprise: f32,
        loss_improvement: f32,
        step: usize,
    ) {
        assert_eq!(keys.len(), values.len());
        assert_eq!(keys.len(), conditions.len());
        for ((key, value), condition) in keys
            .into_iter()
            .zip(values.into_iter())
            .zip(conditions.into_iter())
        {
            self.push_entry(
                normalized(key.clone()),
                value,
                normalized(condition),
                surprise,
                loss_improvement,
                step,
            );
        }
        self.evict_to_capacity(step);
    }

    fn push_entry(
        &mut self,
        key: Vec<f32>,
        value: Vec<f32>,
        context: Vec<f32>,
        surprise: f32,
        loss_improvement: f32,
        step: usize,
    ) {
        let stability = cosine(&key, &normalized(value.clone())).abs();
        self.keys.push(key);
        self.values.push(value);
        self.contexts.push(context);
        self.meta.push(FastMemoryMeta {
            age: 0.0,
            usage_count: 1.0,
            last_used_step: step,
            surprise,
            loss_improvement,
            stability,
        });
    }

    pub fn usage_mean(&self) -> f32 {
        mean_by(&self.meta, |m| m.usage_count)
    }

    pub fn utility_mean(&self) -> f32 {
        mean_by(&self.meta, |m| m.loss_improvement)
    }

    pub fn key_similarity_mean(&self) -> f32 {
        pairwise_similarity_mean(&self.keys)
    }

    fn evict_to_capacity(&mut self, step: usize) {
        while self.keys.len() > self.max_entries {
            let Some((idx, _)) = self
                .meta
                .iter()
                .enumerate()
                .map(|(idx, meta)| (idx, self.importance(meta, step)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
            else {
                break;
            };
            self.keys.remove(idx);
            self.values.remove(idx);
            self.contexts.remove(idx);
            self.meta.remove(idx);
        }
    }

    fn importance(&self, meta: &FastMemoryMeta, step: usize) -> f32 {
        let age = (step.saturating_sub(meta.last_used_step) as f32).max(meta.age);
        0.45 * meta.usage_count
            + 0.25 * meta.surprise
            + 0.60 * meta.loss_improvement.max(0.0)
            + 0.20 * meta.stability
            - 0.05 * age
    }

    fn useful_entries(
        &self,
        min_usage: f32,
        min_utility: f32,
        min_stability: f32,
    ) -> impl Iterator<Item = (&Vec<f32>, &Vec<f32>, &Vec<f32>, &FastMemoryMeta)> {
        self.keys
            .iter()
            .zip(self.values.iter())
            .zip(self.contexts.iter())
            .zip(self.meta.iter())
            .filter_map(move |(((key, value), context), meta)| {
                (meta.usage_count >= min_usage
                    && meta.loss_improvement >= min_utility
                    && meta.stability >= min_stability)
                    .then_some((key, value, context, meta))
            })
    }
}

#[derive(Clone, Debug)]
pub struct LowRankOperator {
    linear: LowRankLinear,
}

impl LowRankOperator {
    pub fn new(d_model: usize, rank: usize, seed: f32) -> Self {
        Self {
            linear: LowRankLinear::new(d_model, d_model, rank, seed),
        }
    }

    pub fn apply_vec(&self, input: &[f32]) -> Vec<f32> {
        self.linear.forward_vec(input)
    }

    pub fn train_pairs(&mut self, inputs: &[Vec<f32>], targets: &[Vec<f32>], lr: f32) -> f32 {
        self.linear.train_batch_mse(inputs, targets, lr)
    }
}

#[derive(Clone, Debug)]
pub struct SlowFpmMemory {
    proto_keys: Vec<Vec<f32>>,
    proto_values: Vec<Vec<f32>>,
    operators: Vec<LowRankOperator>,
    usage: Vec<f32>,
    stability: Vec<f32>,
    utility: Vec<f32>,
    max_prototypes: usize,
    d_model: usize,
    rank: usize,
}

impl SlowFpmMemory {
    pub fn new(max_prototypes: usize, d_model: usize, rank: usize) -> Self {
        Self {
            proto_keys: Vec::new(),
            proto_values: Vec::new(),
            operators: Vec::new(),
            usage: Vec::new(),
            stability: Vec::new(),
            utility: Vec::new(),
            max_prototypes,
            d_model,
            rank,
        }
    }

    pub fn retrieve(
        &self,
        query: &Tensor3,
        conditioning: &Tensor3,
        top_k: usize,
        min_cosine: f32,
        mode: FpmMode,
    ) -> (Tensor3, RetrievalStats) {
        if self.proto_keys.is_empty() {
            return (
                Tensor3::zeros(query.b, query.k, query.d),
                RetrievalStats::default(),
            );
        }
        match mode {
            FpmMode::PrototypeKv => retrieve_latent_bank(
                query,
                &self.proto_keys,
                &self.proto_values,
                self.d_model,
                top_k,
                min_cosine,
            ),
            FpmMode::OperatorLowRank => {
                let mut out = Tensor3::zeros(query.b, query.k, query.d);
                let mut sim_sum = 0.0;
                let mut sim_n = 0usize;
                for bi in 0..query.b {
                    for ti in 0..query.k {
                        let q = query.row(bi, ti);
                        let cond = conditioning.row(bi, ti);
                        let matches = top_cosine(&q, &self.proto_keys, top_k.max(1), min_cosine);
                        if matches.is_empty() {
                            continue;
                        }
                        let mut weights = Vec::with_capacity(matches.len());
                        let mut weight_sum = 0.0;
                        for (_, sim) in &matches {
                            let w = (*sim - min_cosine.max(0.0)).max(0.0) + 1.0e-3;
                            weights.push(w);
                            weight_sum += w;
                        }
                        let mut mixed = vec![0.0; self.d_model];
                        for (((idx, sim), w), slot) in matches.iter().zip(weights.iter()).zip(0..) {
                            let weight = w / weight_sum.max(1.0e-6);
                            let op_delta = self.operators[*idx].apply_vec(&cond);
                            for di in 0..self.d_model {
                                mixed[di] += weight * op_delta[di];
                            }
                            let _ = slot;
                            sim_sum += *sim;
                            sim_n += 1;
                        }
                        out.write_row(bi, ti, &mixed);
                    }
                }
                (
                    out,
                    RetrievalStats {
                        mean_similarity: sim_sum / sim_n.max(1) as f32,
                    },
                )
            }
        }
    }

    pub fn len(&self) -> usize {
        self.proto_keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.proto_keys.is_empty()
    }

    pub fn consolidate_from_fast(&mut self, fast: &FastAssociativeMemory) {
        self.consolidate_from_fast_filtered(
            fast,
            0.0,
            f32::NEG_INFINITY,
            0.0,
            FpmMode::OperatorLowRank,
            0.01,
        );
    }

    pub fn consolidate_from_fast_filtered(
        &mut self,
        fast: &FastAssociativeMemory,
        min_usage: f32,
        min_utility: f32,
        min_stability: f32,
        mode: FpmMode,
        lr: f32,
    ) {
        for (key, value, context, meta) in
            fast.useful_entries(min_usage, min_utility, min_stability)
        {
            if self.proto_keys.len() < self.max_prototypes {
                self.proto_keys.push(key.clone());
                self.proto_values.push(value.clone());
                let mut op = LowRankOperator::new(
                    self.d_model,
                    self.rank,
                    self.proto_keys.len() as f32 * 0.1,
                );
                if matches!(mode, FpmMode::OperatorLowRank) {
                    op.train_pairs(&[context.clone()], &[value.clone()], lr);
                }
                self.operators.push(op);
                self.usage.push(meta.usage_count.max(1.0));
                self.stability.push(meta.stability);
                self.utility.push(meta.loss_improvement);
                continue;
            }
            if let Some((idx, _)) = best_cosine(key, &self.proto_keys) {
                self.usage[idx] += meta.usage_count.max(1.0);
                self.utility[idx] = 0.8 * self.utility[idx] + 0.2 * meta.loss_improvement;
                let alpha = 1.0 / self.usage[idx].max(1.0);
                let old_value = self.proto_values[idx].clone();
                for d in 0..self.d_model {
                    self.proto_keys[idx][d] =
                        (1.0 - alpha) * self.proto_keys[idx][d] + alpha * key[d];
                    self.proto_values[idx][d] =
                        (1.0 - alpha) * self.proto_values[idx][d] + alpha * value[d];
                }
                self.proto_keys[idx] = normalized(std::mem::take(&mut self.proto_keys[idx]));
                self.stability[idx] =
                    0.5 * self.stability[idx] + 0.5 * cosine(value, &old_value).abs();
                if matches!(mode, FpmMode::OperatorLowRank) {
                    self.operators[idx].train_pairs(&[context.clone()], &[value.clone()], lr);
                }
            }
        }
    }

    pub fn usage_mean(&self) -> f32 {
        mean_by(&self.usage, |x| *x)
    }

    pub fn stability_mean(&self) -> f32 {
        mean_by(&self.stability, |x| *x)
    }
}

#[derive(Clone, Debug)]
pub struct MemoryFusion {
    gate_fast: LowRankLinear,
    gate_fpm: LowRankLinear,
    out_proj: LowRankLinear,
    fast_bias: f32,
    fpm_bias: f32,
    pub last_fast_gate_mean: f32,
    pub last_fpm_gate_mean: f32,
}

impl MemoryFusion {
    pub fn new(d_model: usize, rank: usize) -> Self {
        Self {
            gate_fast: LowRankLinear::new(d_model * 3, d_model, rank, 1.1),
            gate_fpm: LowRankLinear::new(d_model * 3, d_model, rank, 1.2),
            out_proj: LowRankLinear::new(d_model * 2, d_model, rank, 1.3),
            fast_bias: 0.0,
            fpm_bias: 0.0,
            last_fast_gate_mean: 0.0,
            last_fpm_gate_mean: 0.0,
        }
    }

    pub fn forward(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        r_fast: &Tensor3,
        r_fpm: &Tensor3,
    ) -> Tensor3 {
        assert_same_3d(x, r_fast);
        assert_same_3d(x, r_fpm);
        let mut out = Tensor3::zeros(x.b, x.k, x.d);
        let mut fast_sum = 0.0;
        let mut fpm_sum = 0.0;
        let mut n: f32 = 0.0;
        for bi in 0..x.b {
            let h = h_prev.row(bi);
            for ti in 0..x.k {
                let x_row = x.row(bi, ti);
                let fast_row = r_fast.row(bi, ti);
                let fpm_row = r_fpm.row(bi, ti);
                let fast_logits = self.gate_fast.forward_vec(&concat3(&x_row, &h, &fast_row));
                let fpm_logits = self.gate_fpm.forward_vec(&concat3(&x_row, &h, &fpm_row));
                let mut gated_fast = vec![0.0; x.d];
                let mut gated_fpm = vec![0.0; x.d];
                for di in 0..x.d {
                    let gf = sigmoid(fast_logits[di] + self.fast_bias);
                    let gs = sigmoid(fpm_logits[di] + self.fpm_bias);
                    gated_fast[di] = gf * fast_row[di];
                    gated_fpm[di] = gs * fpm_row[di];
                    fast_sum += gf;
                    fpm_sum += gs;
                    n += 1.0;
                }
                let fused = self.out_proj.forward_vec(&concat2(&gated_fast, &gated_fpm));
                out.write_row(bi, ti, &fused);
            }
        }
        self.last_fast_gate_mean = fast_sum / n.max(1.0);
        self.last_fpm_gate_mean = fpm_sum / n.max(1.0);
        out
    }

    pub fn train_toward_target(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        r_fast: &Tensor3,
        r_fpm: &Tensor3,
        target: &Tensor3,
        lr: f32,
    ) -> f32 {
        let mut fast_inputs = Vec::with_capacity(x.b * x.k);
        let mut fast_targets = Vec::with_capacity(x.b * x.k);
        let mut fpm_inputs = Vec::with_capacity(x.b * x.k);
        let mut fpm_targets = Vec::with_capacity(x.b * x.k);
        let mut out_inputs = Vec::with_capacity(x.b * x.k);
        let mut out_targets = Vec::with_capacity(x.b * x.k);
        let mut fast_bias_grad = 0.0;
        let mut fpm_bias_grad = 0.0;
        let mut loss = 0.0;
        let mut n = 0usize;
        for bi in 0..x.b {
            let h = h_prev.row(bi);
            for ti in 0..x.k {
                let x_row = x.row(bi, ti);
                let fast_row = r_fast.row(bi, ti);
                let fpm_row = r_fpm.row(bi, ti);
                let target_row = target.row(bi, ti);
                let feature_fast = concat3(&x_row, &h, &fast_row);
                let feature_fpm = concat3(&x_row, &h, &fpm_row);
                let fast_err = mse_vec(&fast_row, &target_row);
                let fpm_err = mse_vec(&fpm_row, &target_row);
                let sum = fast_err + fpm_err + 1.0e-6;
                let desired_fast = clamp01(fpm_err / sum);
                let desired_fpm = clamp01(fast_err / sum);
                fast_inputs.push(feature_fast);
                fast_targets.push(vec![logit(desired_fast); x.d]);
                fpm_inputs.push(feature_fpm);
                fpm_targets.push(vec![logit(desired_fpm); x.d]);
                let gated_fast = vector_scale(&fast_row, desired_fast);
                let gated_fpm = vector_scale(&fpm_row, desired_fpm);
                out_inputs.push(concat2(&gated_fast, &gated_fpm));
                out_targets.push(target_row.clone());
                fast_bias_grad += desired_fast - 0.5;
                fpm_bias_grad += desired_fpm - 0.5;
                loss += mse_vec(&vector_add(&gated_fast, &gated_fpm), &target_row);
                n += 1;
            }
        }
        self.gate_fast
            .train_batch_mse(&fast_inputs, &fast_targets, lr);
        self.gate_fpm.train_batch_mse(&fpm_inputs, &fpm_targets, lr);
        self.out_proj.train_batch_mse(&out_inputs, &out_targets, lr);
        self.fast_bias += lr * (fast_bias_grad / n.max(1) as f32).clamp(-0.25, 0.25);
        self.fpm_bias += lr * (fpm_bias_grad / n.max(1) as f32).clamp(-0.25, 0.25);
        loss / n.max(1) as f32
    }

    pub fn apply_utility_feedback(&mut self, utility: f32, lr: f32) {
        let signal = utility.clamp(-1.0, 1.0);
        self.fast_bias = (self.fast_bias + lr * signal).clamp(-4.0, 4.0);
        self.fpm_bias = (self.fpm_bias + 0.5 * lr * signal).clamp(-4.0, 4.0);
    }

    pub fn biases(&self) -> (f32, f32) {
        (self.fast_bias, self.fpm_bias)
    }
}

#[derive(Clone, Debug)]
pub struct SlotRouter {
    slot_anchors: Vec<Vec<f32>>,
    token_query: LowRankLinear,
    slot_key: LowRankLinear,
    temperature: f32,
    h_mix: f32,
}

#[derive(Clone, Debug)]
pub struct CrossRead {
    token_query: LowRankLinear,
    slot_key: LowRankLinear,
    slot_value: LowRankLinear,
    temperature: f32,
    residual_mix: f32,
}

impl SlotRouter {
    pub fn new(slot_count: usize, d_model: usize, rank: usize) -> Self {
        let mut slot_anchors = Vec::with_capacity(slot_count.max(1));
        for si in 0..slot_count.max(1) {
            let anchor = (0..d_model)
                .map(|di| ((((si + 1) * (di + 7)) as f32) * 0.019).sin() * 0.1)
                .collect();
            slot_anchors.push(anchor);
        }
        Self {
            slot_anchors,
            token_query: LowRankLinear::new(d_model, d_model, rank, 2.1),
            slot_key: LowRankLinear::new(d_model, d_model, rank, 2.2),
            temperature: 1.0,
            h_mix: 0.25,
        }
    }

    pub fn route(
        &self,
        x: &Tensor3,
        memory: &Tensor3,
        h_prev: &Tensor2,
    ) -> (Tensor3, Tensor3, Tensor3, RoutingDiagnostics) {
        let slot_count = self.slot_anchors.len().max(1);
        let token_features = Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
            x.get(bi, ti, di) + memory.get(bi, ti, di) + self.h_mix * h_prev.get(bi, di)
        });
        let slot_keys: Vec<Vec<f32>> = self
            .slot_anchors
            .iter()
            .map(|anchor| normalized(self.slot_key.forward_vec(anchor)))
            .collect();
        let mut weights = Tensor3::zeros(x.b, x.k, slot_count);
        let mut slots = Tensor3::zeros(x.b, slot_count, x.d);
        let mut entropy = 0.0;
        let mut sharpness = 0.0;
        let mut usage = vec![0.0; slot_count];
        for bi in 0..x.b {
            for ti in 0..x.k {
                let query = normalized(self.token_query.forward_vec(&token_features.row(bi, ti)));
                let logits = slot_keys
                    .iter()
                    .enumerate()
                    .map(|(si, key)| {
                        let pos_bias = slot_kernel_weight(ti, si, x.k, slot_count);
                        (cosine(&query, key) + 0.15 * pos_bias) / self.temperature.max(1.0e-3)
                    })
                    .collect::<Vec<_>>();
                let probs = softmax(&logits);
                let max_prob = probs.iter().copied().fold(0.0, f32::max);
                sharpness += max_prob;
                entropy += entropy_of(&probs);
                for si in 0..slot_count {
                    usage[si] += probs[si];
                    weights.set(bi, ti, si, probs[si]);
                    for di in 0..x.d {
                        let prev = slots.get(bi, si, di);
                        slots.set(
                            bi,
                            si,
                            di,
                            prev + probs[si] * token_features.get(bi, ti, di),
                        );
                    }
                }
            }
        }
        for bi in 0..x.b {
            for si in 0..slot_count {
                let mut norm = 0.0;
                for ti in 0..x.k {
                    norm += weights.get(bi, ti, si);
                }
                for di in 0..x.d {
                    let anchor = self.slot_anchors[si][di];
                    let pooled = slots.get(bi, si, di) / norm.max(1.0e-6);
                    slots.set(bi, si, di, (pooled + anchor).tanh());
                }
            }
        }
        let total = (x.b * x.k).max(1) as f32;
        let usage_dist: Vec<f32> = usage.iter().map(|u| u / total).collect();
        let collapse = usage_dist.iter().copied().fold(0.0, f32::max);
        (
            slots,
            token_features,
            weights,
            RoutingDiagnostics {
                mean_routing_entropy: entropy / total,
                slot_utilization: usage_dist,
                max_slot_collapse_ratio: collapse,
                attention_sharpness: sharpness / total,
            },
        )
    }

    pub fn train_reconstruction_fd(
        &mut self,
        x: &Tensor3,
        memory: &Tensor3,
        h_prev: &Tensor2,
        readback: &CrossRead,
        target: &Tensor3,
        lr: f32,
    ) -> f32 {
        let base_loss = self.reconstruction_loss(x, memory, h_prev, readback, target);
        let eps = 1.0e-3;
        let base = [self.temperature, self.h_mix];
        let mut grad = [0.0f32; 2];
        for i in 0..2 {
            let mut plus = base;
            plus[i] += eps;
            self.temperature = plus[0].max(0.1);
            self.h_mix = plus[1];
            let plus_loss = self.reconstruction_loss(x, memory, h_prev, readback, target);
            grad[i] = (plus_loss - base_loss) / eps;
        }
        self.temperature = (base[0] - lr * grad[0].clamp(-1.0, 1.0)).clamp(0.1, 4.0);
        self.h_mix = (base[1] - lr * grad[1].clamp(-1.0, 1.0)).clamp(-1.0, 1.0);
        base_loss
    }

    fn reconstruction_loss(
        &self,
        x: &Tensor3,
        memory: &Tensor3,
        h_prev: &Tensor2,
        readback: &CrossRead,
        target: &Tensor3,
    ) -> f32 {
        let (slots, token_features, _, _) = self.route(x, memory, h_prev);
        let (recon, _) = readback.read(&token_features, &slots);
        tensor_mse(&recon, target)
    }
}

impl CrossRead {
    pub fn new(d_model: usize, rank: usize) -> Self {
        Self {
            token_query: LowRankLinear::new(d_model, d_model, rank, 2.3),
            slot_key: LowRankLinear::new(d_model, d_model, rank, 2.4),
            slot_value: LowRankLinear::new(d_model, d_model, rank, 2.5),
            temperature: 1.0,
            residual_mix: 0.35,
        }
    }

    pub fn read(
        &self,
        token_features: &Tensor3,
        solved_slots: &Tensor3,
    ) -> (Tensor3, RoutingDiagnostics) {
        let mut out = Tensor3::zeros(token_features.b, token_features.k, token_features.d);
        let mut entropy = 0.0;
        let mut sharpness = 0.0;
        let mut usage = vec![0.0; solved_slots.k];
        for bi in 0..token_features.b {
            let slot_keys_b = (0..solved_slots.k)
                .map(|si| normalized(self.slot_key.forward_vec(&solved_slots.row(bi, si))))
                .collect::<Vec<_>>();
            for ti in 0..token_features.k {
                let query = normalized(self.token_query.forward_vec(&token_features.row(bi, ti)));
                let logits = slot_keys_b
                    .iter()
                    .enumerate()
                    .map(|(_, key)| cosine(&query, key) / self.temperature.max(1.0e-3))
                    .collect::<Vec<_>>();
                let probs = softmax(&logits);
                let max_prob = probs.iter().copied().fold(0.0, f32::max);
                entropy += entropy_of(&probs);
                sharpness += max_prob;
                let mut mixed = vec![0.0; token_features.d];
                for si in 0..solved_slots.k {
                    usage[si] += probs[si];
                    let slot_value = self.slot_value.forward_vec(&solved_slots.row(bi, si));
                    for di in 0..token_features.d {
                        mixed[di] += probs[si] * slot_value[di];
                    }
                }
                let token_row = token_features.row(bi, ti);
                let decoded = vector_add(
                    &vector_scale(&token_row, self.residual_mix),
                    &vector_scale(&mixed, 1.0 - self.residual_mix),
                );
                out.write_row(bi, ti, &decoded);
            }
        }
        let total = (token_features.b * token_features.k).max(1) as f32;
        let usage_dist: Vec<f32> = usage.iter().map(|u| u / total).collect();
        let collapse = usage_dist.iter().copied().fold(0.0, f32::max);
        (
            out,
            RoutingDiagnostics {
                mean_routing_entropy: entropy / total,
                slot_utilization: usage_dist,
                max_slot_collapse_ratio: collapse,
                attention_sharpness: sharpness / total,
            },
        )
    }

    pub fn train_reconstruction_fd(
        &mut self,
        token_features: &Tensor3,
        solved_slots: &Tensor3,
        target: &Tensor3,
        lr: f32,
    ) -> f32 {
        let base_loss = tensor_mse(&self.read(token_features, solved_slots).0, target);
        let eps = 1.0e-3;
        let base = [self.temperature, self.residual_mix];
        let mut grad = [0.0f32; 2];
        for i in 0..2 {
            let mut plus = base;
            plus[i] += eps;
            self.temperature = plus[0].max(0.1);
            self.residual_mix = plus[1].clamp(0.0, 1.0);
            let plus_loss = tensor_mse(&self.read(token_features, solved_slots).0, target);
            grad[i] = (plus_loss - base_loss) / eps;
        }
        self.temperature = (base[0] - lr * grad[0].clamp(-1.0, 1.0)).clamp(0.1, 4.0);
        self.residual_mix = (base[1] - lr * grad[1].clamp(-1.0, 1.0)).clamp(0.0, 1.0);
        base_loss
    }
}

#[derive(Clone, Debug)]
pub struct DeqMixer {
    mode: DeqMixerMode,
    conv_kernel: Vec<[f32; 3]>,
    conv_gate: Vec<f32>,
    scan_gate: Vec<f32>,
}

impl DeqMixer {
    pub fn new(d_model: usize, mode: DeqMixerMode) -> Self {
        let mut conv_kernel = vec![[0.0; 3]; d_model];
        for (di, kernel) in conv_kernel.iter_mut().enumerate() {
            kernel[0] = 0.55 + di as f32 * 0.001;
            kernel[1] = 0.30;
            kernel[2] = 0.15;
        }
        Self {
            mode,
            conv_kernel,
            conv_gate: vec![0.5; d_model],
            scan_gate: vec![0.5; d_model],
        }
    }

    pub fn set_mode(&mut self, mode: DeqMixerMode) {
        self.mode = mode;
    }

    pub fn forward(&self, u: &Tensor3) -> Tensor3 {
        match self.mode {
            DeqMixerMode::AvgCausal => Tensor3::from_fn(u.b, u.k, u.d, |bi, ti, di| {
                let mut acc = 0.0;
                let mut norm = 0.0;
                for past in 0..=ti {
                    let dist = (ti - past) as f32;
                    let weight = 1.0 / (1.0 + dist);
                    acc += weight * u.get(bi, past, di);
                    norm += weight;
                }
                acc / norm.max(1.0e-6)
            }),
            DeqMixerMode::DepthwiseConv => {
                let mut out = Tensor3::zeros(u.b, u.k, u.d);
                for bi in 0..u.b {
                    for ti in 0..u.k {
                        for di in 0..u.d {
                            let kernel = self.conv_kernel[di];
                            let local = u.get(bi, ti, di);
                            let prev1 = if ti >= 1 { u.get(bi, ti - 1, di) } else { 0.0 };
                            let prev2 = if ti >= 2 { u.get(bi, ti - 2, di) } else { 0.0 };
                            let conv = kernel[0] * local + kernel[1] * prev1 + kernel[2] * prev2;
                            let gate = sigmoid(self.conv_gate[di]);
                            out.set(bi, ti, di, gate * conv + (1.0 - gate) * local);
                        }
                    }
                }
                out
            }
            DeqMixerMode::GatedScan => {
                let mut out = Tensor3::zeros(u.b, u.k, u.d);
                for bi in 0..u.b {
                    let mut state = vec![0.0; u.d];
                    for ti in 0..u.k {
                        for (di, state_di) in state.iter_mut().enumerate().take(u.d) {
                            let gate = sigmoid(self.scan_gate[di]);
                            *state_di = gate * *state_di + (1.0 - gate) * u.get(bi, ti, di);
                            out.set(bi, ti, di, *state_di);
                        }
                    }
                }
                out
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct DeqTransition {
    d_model: usize,
    mixer: DeqMixer,
    w_z: f32,
    w_x: f32,
    w_h: f32,
    w_memory: f32,
    w_local: f32,
    w_mixed: f32,
    w_neighbor: f32,
}

impl DeqTransition {
    pub fn new(d_model: usize, mixer_mode: DeqMixerMode) -> Self {
        Self {
            d_model,
            mixer: DeqMixer::new(d_model, mixer_mode),
            w_z: 1.0,
            w_x: 1.0,
            w_h: 1.0,
            w_memory: 1.0,
            w_local: 0.55,
            w_mixed: 0.35,
            w_neighbor: 0.10,
        }
    }

    pub fn set_mixer_mode(&mut self, mode: DeqMixerMode) {
        self.mixer.set_mode(mode);
    }

    pub fn forward(&self, z: &Tensor3, x: &Tensor3, h_prev: &Tensor2, memory: &Tensor3) -> Tensor3 {
        assert_same_3d(z, x);
        assert_same_3d(z, memory);
        let mut u = Tensor3::zeros(z.b, z.k, z.d);
        for bi in 0..z.b {
            for ti in 0..z.k {
                for di in 0..z.d {
                    let h = h_prev.get(bi, di);
                    let input = self.w_z * z.get(bi, ti, di)
                        + self.w_x * x.get(bi, ti, di)
                        + self.w_h * h
                        + self.w_memory * memory.get(bi, ti, di);
                    u.set(bi, ti, di, input);
                }
            }
        }
        let mixed = self.mixer.forward(&u);
        Tensor3::from_fn(z.b, z.k, z.d, |bi, ti, di| {
            let local = u.get(bi, ti, di);
            let m = mixed.get(bi, ti, di);
            let neighbor = mixed.get(bi, ti, (di + 1) % self.d_model);
            rms_norm(self.w_local * local + self.w_mixed * m + self.w_neighbor * neighbor)
        })
    }

    fn residual_loss(
        &self,
        z_star: &Tensor3,
        x: &Tensor3,
        h_prev: &Tensor2,
        memory: &Tensor3,
    ) -> f32 {
        self.forward(z_star, x, h_prev, memory)
            .residual_rms(z_star)
            .powi(2)
    }

    fn train_residual_fd(
        &mut self,
        z_star: &Tensor3,
        x: &Tensor3,
        h_prev: &Tensor2,
        memory: &Tensor3,
        lr: f32,
    ) -> f32 {
        let base_loss = self.residual_loss(z_star, x, h_prev, memory);
        let eps = 1.0e-3;
        let base = self.params();
        let mut grad = [0.0f32; 7];
        for i in 0..grad.len() {
            let mut plus = base;
            plus[i] += eps;
            self.set_params(plus);
            let plus_loss = self.residual_loss(z_star, x, h_prev, memory);
            grad[i] = (plus_loss - base_loss) / eps;
        }
        let mut next = base;
        for i in 0..next.len() {
            next[i] = (next[i] - lr * grad[i].clamp(-1.0, 1.0)).clamp(-2.0, 2.0);
        }
        self.set_params(next);
        base_loss
    }

    fn params(&self) -> [f32; 7] {
        [
            self.w_z,
            self.w_x,
            self.w_h,
            self.w_memory,
            self.w_local,
            self.w_mixed,
            self.w_neighbor,
        ]
    }

    fn set_params(&mut self, params: [f32; 7]) {
        self.w_z = params[0];
        self.w_x = params[1];
        self.w_h = params[2];
        self.w_memory = params[3];
        self.w_local = params[4];
        self.w_mixed = params[5];
        self.w_neighbor = params[6];
    }
}

#[derive(Clone, Debug)]
pub struct BlockDeq {
    transition: DeqTransition,
    max_iter: usize,
    tol: f32,
    damping: f32,
}

impl BlockDeq {
    pub fn new(d_model: usize, max_iter: usize, tol: f32, mixer_mode: DeqMixerMode) -> Self {
        Self {
            transition: DeqTransition::new(d_model, mixer_mode),
            max_iter,
            tol,
            damping: 0.65,
        }
    }

    pub fn set_mixer_mode(&mut self, mode: DeqMixerMode) {
        self.transition.set_mixer_mode(mode);
    }

    pub fn solve(&self, x: &Tensor3, h_prev: &Tensor2, memory: &Tensor3) -> BlockDeqOutput {
        let mut z = init_z(x, h_prev, memory);
        let mut residual = f32::INFINITY;
        let mut iterations = 0;
        for iter in 0..self.max_iter {
            let z_next = self.transition.forward(&z, x, h_prev, memory);
            residual = z_next.residual_rms(&z);
            let delta = z_next.add_scaled(&z, -1.0);
            z = z.add_scaled(&delta, self.damping);
            iterations = iter + 1;
            if residual < self.tol {
                break;
            }
        }
        BlockDeqOutput {
            z_star: z,
            iterations,
            residual,
        }
    }

    pub fn train_transition_residual(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        memory: &Tensor3,
        z_star: &Tensor3,
        lr: f32,
    ) -> f32 {
        self.transition
            .train_residual_fd(z_star, x, h_prev, memory, lr)
    }
}

#[derive(Clone, Debug)]
pub struct RecurrentStateUpdate {
    candidate_h: f32,
    candidate_summary: f32,
    gate_h: f32,
    gate_summary: f32,
    gate_bias: f32,
}

impl RecurrentStateUpdate {
    pub fn new() -> Self {
        Self {
            candidate_h: 0.5,
            candidate_summary: 0.5,
            gate_h: 0.25,
            gate_summary: 0.75,
            gate_bias: 0.0,
        }
    }

    pub fn forward(&self, h_prev: &Tensor2, block_summary: &Tensor2) -> Tensor2 {
        assert_eq!(h_prev.b, block_summary.b);
        assert_eq!(h_prev.d, block_summary.d);
        let mut out = Tensor2::zeros(h_prev.b, h_prev.d);
        for bi in 0..h_prev.b {
            for di in 0..h_prev.d {
                let hp = h_prev.get(bi, di);
                let s = block_summary.get(bi, di);
                let candidate = (self.candidate_h * hp + self.candidate_summary * s).tanh();
                let gate = sigmoid(self.gate_bias + self.gate_h * hp + self.gate_summary * s);
                out.set(bi, di, (1.0 - gate) * hp + gate * candidate);
            }
        }
        out
    }

    pub fn train_toward_summary(
        &mut self,
        h_prev: &Tensor2,
        block_summary: &Tensor2,
        lr: f32,
    ) -> f32 {
        let base_loss = self.summary_loss(h_prev, block_summary);
        let eps = 1.0e-3;
        let base = self.params();
        let mut grad = [0.0f32; 5];
        for i in 0..grad.len() {
            let mut plus = base;
            plus[i] += eps;
            self.set_params(plus);
            let plus_loss = self.summary_loss(h_prev, block_summary);
            grad[i] = (plus_loss - base_loss) / eps;
        }
        let mut next = base;
        for i in 0..next.len() {
            next[i] = (next[i] - lr * grad[i].clamp(-1.0, 1.0)).clamp(-4.0, 4.0);
        }
        self.set_params(next);
        base_loss
    }

    fn summary_loss(&self, h_prev: &Tensor2, block_summary: &Tensor2) -> f32 {
        let h_curr = self.forward(h_prev, block_summary);
        let ss = h_curr
            .data
            .iter()
            .zip(block_summary.data.iter())
            .map(|(h, s)| {
                let diff = h - s;
                diff * diff
            })
            .sum::<f32>();
        ss / h_curr.data.len().max(1) as f32
    }

    fn params(&self) -> [f32; 5] {
        [
            self.candidate_h,
            self.candidate_summary,
            self.gate_h,
            self.gate_summary,
            self.gate_bias,
        ]
    }

    fn set_params(&mut self, params: [f32; 5]) {
        self.candidate_h = params[0];
        self.candidate_summary = params[1];
        self.gate_h = params[2];
        self.gate_summary = params[3];
        self.gate_bias = params[4];
    }
}

#[derive(Clone, Debug)]
pub struct Decoder {
    vocab_size: usize,
    d_model: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct DecoderTrainOutput {
    pub loss: f32,
    pub grad_z: Tensor3,
}

impl Decoder {
    pub fn new(vocab_size: usize, d_model: usize) -> Self {
        let mut weight = vec![0.0; vocab_size * d_model];
        for v in 0..vocab_size {
            for di in 0..d_model {
                weight[v * d_model + di] =
                    (((v + 1) * (di + 5)) as f32 * 0.011).cos() / (d_model as f32).sqrt();
            }
        }
        Self {
            vocab_size,
            d_model,
            weight,
            bias: vec![0.0; vocab_size],
        }
    }

    pub fn forward(&self, z_star: &Tensor3) -> Tensor3 {
        assert_eq!(z_star.d, self.d_model);
        Tensor3::from_fn(z_star.b, z_star.k, self.vocab_size, |bi, ti, v| {
            let mut acc = self.bias[v];
            for di in 0..z_star.d {
                acc += z_star.get(bi, ti, di) * self.weight[v * self.d_model + di];
            }
            acc
        })
    }

    pub fn train_cross_entropy(
        &mut self,
        z_star: &Tensor3,
        targets: &[u32],
        lr: f32,
    ) -> DecoderTrainOutput {
        assert_eq!(z_star.d, self.d_model);
        assert_eq!(targets.len(), z_star.b * z_star.k);
        if self.vocab_size == 0 {
            return DecoderTrainOutput {
                loss: 0.0,
                grad_z: Tensor3::zeros(z_star.b, z_star.k, z_star.d),
            };
        }

        let mut grad_w = vec![0.0; self.weight.len()];
        let mut grad_b = vec![0.0; self.bias.len()];
        let mut grad_z = Tensor3::zeros(z_star.b, z_star.k, z_star.d);
        let mut loss = 0.0;
        let n = (z_star.b * z_star.k).max(1) as f32;
        let mut logits = vec![0.0; self.vocab_size];
        let mut probs = vec![0.0; self.vocab_size];

        for bi in 0..z_star.b {
            for ti in 0..z_star.k {
                let target = targets[bi * z_star.k + ti] as usize % self.vocab_size;
                let mut max_logit = f32::NEG_INFINITY;
                for v in 0..self.vocab_size {
                    let mut acc = self.bias[v];
                    for di in 0..self.d_model {
                        acc += z_star.get(bi, ti, di) * self.weight[v * self.d_model + di];
                    }
                    logits[v] = acc;
                    max_logit = max_logit.max(acc);
                }
                let mut denom = 0.0;
                for v in 0..self.vocab_size {
                    let p = (logits[v] - max_logit).exp();
                    probs[v] = p;
                    denom += p;
                }
                let inv_denom = 1.0 / denom.max(1.0e-8);
                loss += -((probs[target] * inv_denom).max(1.0e-8)).ln();
                for v in 0..self.vocab_size {
                    let mut grad = probs[v] * inv_denom;
                    if v == target {
                        grad -= 1.0;
                    }
                    grad /= n;
                    grad_b[v] += grad;
                    for di in 0..self.d_model {
                        grad_w[v * self.d_model + di] += grad * z_star.get(bi, ti, di);
                        let prev = grad_z.get(bi, ti, di);
                        grad_z.set(bi, ti, di, prev + grad * self.weight[v * self.d_model + di]);
                    }
                }
            }
        }

        let clip = 1.0;
        for (w, g) in self.weight.iter_mut().zip(grad_w.iter()) {
            *w -= lr * g.clamp(-clip, clip);
        }
        for (b, g) in self.bias.iter_mut().zip(grad_b.iter()) {
            *b -= lr * g.clamp(-clip, clip);
        }

        DecoderTrainOutput {
            loss: loss / n,
            grad_z,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlockDeqModel {
    pub embed: TokenEmbedding,
    pub memory_projection: MemoryProjection,
    pub fast_memory: FastAssociativeMemory,
    pub fpm: SlowFpmMemory,
    pub fusion: MemoryFusion,
    pub slot_router: SlotRouter,
    pub cross_read: CrossRead,
    pub deq: BlockDeq,
    pub state_update: RecurrentStateUpdate,
    pub decoder: Decoder,
    pub slot_count: usize,
    pub projection_rank: usize,
    pub mixer_mode: DeqMixerMode,
}

impl BlockDeqModel {
    pub fn new(config: &ArchitectureConfig, fast_entries: usize, fpm_prototypes: usize) -> Self {
        let projection_rank = DEFAULT_PROJECTION_RANK.min(config.d_r.max(1));
        let slot_count = config.h_slots.max(1);
        let mixer_mode = DeqMixerMode::DepthwiseConv;
        Self {
            embed: TokenEmbedding::new(config.vocab_size, config.d_r),
            memory_projection: MemoryProjection::new(config.d_r, projection_rank),
            fast_memory: FastAssociativeMemory::new(fast_entries, config.d_r),
            fpm: SlowFpmMemory::new(fpm_prototypes, config.d_r, projection_rank),
            fusion: MemoryFusion::new(config.d_r, projection_rank),
            slot_router: SlotRouter::new(slot_count, config.d_r, projection_rank),
            cross_read: CrossRead::new(config.d_r, projection_rank),
            deq: BlockDeq::new(
                config.d_r,
                config.max_deq_iters,
                config.deq_epsilon,
                mixer_mode,
            ),
            state_update: RecurrentStateUpdate::new(),
            decoder: Decoder::new(config.vocab_size, config.d_r),
            slot_count,
            projection_rank,
            mixer_mode,
        }
    }

    pub fn forward_block(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        train: bool,
    ) -> ModelBlockOutput {
        self.forward_block_with_options(tokens, batch, block_len, h_prev, true, train)
    }

    pub fn forward_block_with_options(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        use_memory: bool,
        write_memory: bool,
    ) -> ModelBlockOutput {
        self.forward_block_with_options_at_step(
            tokens,
            batch,
            block_len,
            h_prev,
            DeqFieldMode::Block,
            FpmMode::PrototypeKv,
            use_memory,
            false,
            write_memory,
            1,
            0.0,
            0,
        )
    }

    pub fn forward_block_with_memory_options(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        use_fast_memory: bool,
        use_fpm_memory: bool,
        write_memory: bool,
    ) -> ModelBlockOutput {
        self.forward_block_with_options_at_step(
            tokens,
            batch,
            block_len,
            h_prev,
            DeqFieldMode::Block,
            FpmMode::PrototypeKv,
            use_fast_memory,
            use_fpm_memory,
            write_memory,
            1,
            0.0,
            0,
        )
    }

    fn forward_block_with_options_at_step(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        field_mode: DeqFieldMode,
        fpm_mode: FpmMode,
        use_fast_memory: bool,
        use_fpm_memory: bool,
        write_memory: bool,
        retrieval_top_k: usize,
        retrieval_min_cosine: f32,
        step: usize,
    ) -> ModelBlockOutput {
        assert_eq!(h_prev.b, batch);
        let x = self.embed.forward(tokens, batch, block_len);
        let projected =
            self.memory_projection
                .project_entries(&x, h_prev, &x, &Tensor2::zeros(batch, x.d));
        let q = projected.queries.clone();
        let (r_fast, fast_retrieval) = if use_fast_memory {
            self.fast_memory
                .retrieve_and_touch(&q, step, retrieval_top_k, retrieval_min_cosine)
        } else {
            (
                Tensor3::zeros(batch, block_len, x.d),
                RetrievalStats::default(),
            )
        };
        let fast_conditioning = Tensor3::from_fn(batch, block_len, x.d, |bi, ti, di| {
            x.get(bi, ti, di) + h_prev.get(bi, di)
        });
        let (r_fpm, fpm_retrieval) = if use_fpm_memory {
            self.fpm.retrieve(
                &q,
                &fast_conditioning,
                retrieval_top_k,
                retrieval_min_cosine,
                fpm_mode,
            )
        } else {
            (
                Tensor3::zeros(batch, block_len, x.d),
                RetrievalStats::default(),
            )
        };
        let memory = self.fusion.forward(&x, h_prev, &r_fast, &r_fpm);
        let (
            solve_x,
            solve_memory,
            solve_z,
            conditioned_state,
            z_star,
            summary,
            deq_iterations,
            deq_residual,
            routing_diagnostics,
        ) = match field_mode {
            DeqFieldMode::Block => {
                let deq_out = self.deq.solve(&x, h_prev, &memory);
                let summary = deq_out.z_star.last_position();
                (
                    x.clone(),
                    memory.clone(),
                    deq_out.z_star.clone(),
                    deq_out.z_star.clone(),
                    deq_out.z_star,
                    summary,
                    deq_out.iterations,
                    deq_out.residual,
                    RoutingDiagnostics::default(),
                )
            }
            DeqFieldMode::Slots => {
                let (slot_x, token_features, _, router_diag) =
                    self.slot_router.route(&x, &memory, h_prev);
                let slot_memory = self.slot_router.route(&memory, &memory, h_prev).0;
                let deq_out = self.deq.solve(&slot_x, h_prev, &slot_memory);
                let (token_z, read_diag) = self.cross_read.read(&token_features, &deq_out.z_star);
                let summary = deq_out.z_star.mean_positions();
                (
                    slot_x,
                    slot_memory,
                    deq_out.z_star.clone(),
                    token_features,
                    token_z,
                    summary,
                    deq_out.iterations,
                    deq_out.residual,
                    RoutingDiagnostics {
                        mean_routing_entropy: 0.5
                            * (router_diag.mean_routing_entropy + read_diag.mean_routing_entropy),
                        slot_utilization: if router_diag.slot_utilization.is_empty() {
                            read_diag.slot_utilization
                        } else {
                            router_diag.slot_utilization
                        },
                        max_slot_collapse_ratio: router_diag
                            .max_slot_collapse_ratio
                            .max(read_diag.max_slot_collapse_ratio),
                        attention_sharpness: read_diag.attention_sharpness,
                    },
                )
            }
        };
        let logits = self.decoder.forward(&z_star);
        let h_curr = self.state_update.forward(h_prev, &summary);
        if write_memory {
            let projected = self
                .memory_projection
                .project_entries(&x, h_prev, &z_star, &h_curr);
            self.fast_memory.write_projected_entries_with_context(
                projected.keys,
                projected.values,
                projected.conditions,
                0.0,
                0.0,
                step,
            );
        }
        ModelBlockOutput {
            logits,
            h_curr,
            x,
            query: q,
            r_fast,
            r_fpm,
            memory,
            z_star,
            solve_x,
            solve_memory,
            solve_z,
            conditioned_state,
            deq_iterations,
            deq_residual,
            fast_gate_mean: self.fusion.last_fast_gate_mean,
            fpm_gate_mean: self.fusion.last_fpm_gate_mean,
            fast_retrieval_similarity: fast_retrieval.mean_similarity,
            fpm_retrieval_similarity: fpm_retrieval.mean_similarity,
            projection_diagnostics: projected.diagnostics,
            routing_diagnostics,
        }
    }

    pub fn train_decoder_on_block(
        &mut self,
        z_star: &Tensor3,
        targets: &[u32],
        lr: f32,
    ) -> DecoderTrainOutput {
        self.decoder.train_cross_entropy(z_star, targets, lr)
    }

    pub fn train_embedding_straight_through(
        &mut self,
        tokens: &[u32],
        grad_z: &Tensor3,
        lr: f32,
    ) -> f32 {
        self.embed.train_straight_through(tokens, grad_z, lr)
    }

    pub fn train_memory_gates_from_utility(&mut self, utility: f32, lr: f32) {
        self.fusion.apply_utility_feedback(utility, lr);
    }

    pub fn train_block_step(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        step: usize,
        train: &BlockTrainConfig,
    ) -> BlockTrainStepOutput {
        self.slot_count = train.slot_count.max(1);
        self.projection_rank = train.projection_rank.max(1);
        self.mixer_mode = train.mixer_mode;
        self.deq.set_mixer_mode(train.mixer_mode);

        let targets = next_token_targets(tokens, self.decoder.vocab_size);
        let any_memory_enabled = train.use_memory || train.use_fpm_memory;
        let ablated_without_memory = if any_memory_enabled {
            Some(self.forward_block_with_options_at_step(
                tokens,
                batch,
                block_len,
                h_prev,
                train.field_mode,
                train.fpm_mode,
                false,
                false,
                false,
                train.memory_retrieval_top_k,
                train.memory_retrieval_min_cosine,
                step,
            ))
        } else {
            None
        };
        let loss_without_memory = ablated_without_memory
            .as_ref()
            .map(|ablated| block_cross_entropy_loss(&ablated.logits, &targets));

        let out = self.forward_block_with_options_at_step(
            tokens,
            batch,
            block_len,
            h_prev,
            train.field_mode,
            train.fpm_mode,
            train.use_memory,
            train.use_fpm_memory,
            false,
            train.memory_retrieval_top_k,
            train.memory_retrieval_min_cosine,
            step,
        );
        let loss_pre = block_cross_entropy_loss(&out.logits, &targets);
        let memory_utility = loss_without_memory
            .map(|loss| loss - loss_pre)
            .unwrap_or(0.0);
        let target_delta = expand_delta_to_tokens(h_prev, &out.h_curr, block_len);
        let state_update_loss = if train.train_state_update {
            self.state_update.train_toward_summary(
                h_prev,
                &out.z_star.last_position(),
                train.state_lr,
            )
        } else {
            0.0
        };
        let deq_residual_loss = if train.train_deq_transition {
            self.deq.train_transition_residual(
                &out.solve_x,
                h_prev,
                &out.solve_memory,
                &out.solve_z,
                train.deq_lr,
            )
        } else {
            0.0
        };
        let memory_projection_loss = if train.train_memory_projection {
            self.memory_projection.train_transition_loss(
                &out.x,
                h_prev,
                &out.z_star,
                &out.h_curr,
                train.memory_projection_lr,
            )
        } else {
            self.memory_projection
                .transition_loss(&out.x, h_prev, &out.z_star, &out.h_curr)
        };
        let fast_retrieval_loss = tensor_mse(&out.r_fast, &target_delta);
        let fpm_retrieval_loss = tensor_mse(&out.r_fpm, &target_delta);
        let fused_memory_loss = self.fusion.train_toward_target(
            &out.x,
            h_prev,
            &out.r_fast,
            &out.r_fpm,
            &target_delta,
            train.gate_lr,
        );
        if train.field_mode == DeqFieldMode::Slots && train.train_slot_router {
            let _ = self.slot_router.train_reconstruction_fd(
                &out.x,
                &out.memory,
                h_prev,
                &self.cross_read,
                &out.z_star,
                train.router_lr,
            );
        }
        if train.field_mode == DeqFieldMode::Slots && train.train_cross_read {
            let (slot_field, token_features, _, _) =
                self.slot_router.route(&out.x, &out.memory, h_prev);
            let _ = self.cross_read.train_reconstruction_fd(
                &token_features,
                &slot_field,
                &out.z_star,
                train.cross_read_lr,
            );
        }
        let memory_written = train.use_memory
            && (step < train.memory_warmup_writes
                || memory_utility >= train.memory_write_min_utility);
        if memory_written {
            let projected =
                self.memory_projection
                    .project_entries(&out.x, h_prev, &out.z_star, &out.h_curr);
            self.fast_memory.write_projected_entries_with_context(
                projected.keys,
                projected.values,
                projected.conditions,
                loss_pre,
                memory_utility,
                step,
            );
        }
        if any_memory_enabled {
            self.train_memory_gates_from_utility(memory_utility, train.gate_lr);
        }

        let train_out = if train.train_decoder {
            Some(self.train_decoder_on_block(&out.z_star, &targets, train.decoder_lr))
        } else {
            None
        };
        let embed_grad_rms = if train.train_embedding {
            train_out.as_ref().map_or(0.0, |train_out| {
                self.train_embedding_straight_through(tokens, &train_out.grad_z, train.embed_lr)
            })
        } else {
            0.0
        };
        let should_consolidate = train.consolidate_fpm
            && train.use_memory
            && train.use_fpm_memory
            && train.fpm_consolidate_every > 0
            && step > 0
            && step % train.fpm_consolidate_every == 0;
        if should_consolidate {
            self.fpm.consolidate_from_fast_filtered(
                &self.fast_memory,
                train.fpm_min_usage,
                train.fpm_min_utility,
                train.fpm_min_stability,
                train.fpm_mode,
                train.fpm_operator_lr,
            );
        }
        let post_logits = self.decoder.forward(&out.z_star);
        let loss_post = block_cross_entropy_loss(&post_logits, &targets);
        let (fast_gate_bias, fpm_gate_bias) = self.fusion.biases();
        let deq_iterations_without_memory = ablated_without_memory
            .as_ref()
            .map_or(out.deq_iterations, |ablated| ablated.deq_iterations);
        let deq_residual_without_memory = ablated_without_memory
            .as_ref()
            .map_or(out.deq_residual, |ablated| ablated.deq_residual);
        let metrics = BlockTrainMetrics {
            loss_pre,
            loss_train: train_out.as_ref().map_or(loss_pre, |out| out.loss),
            loss_post,
            memory_utility,
            memory_written,
            fast_entries: self.fast_memory.len(),
            fpm_prototypes: self.fpm.len(),
            fast_usage_mean: self.fast_memory.usage_mean(),
            fast_utility_mean: self.fast_memory.utility_mean(),
            fast_key_similarity_mean: self.fast_memory.key_similarity_mean(),
            fpm_usage_mean: self.fpm.usage_mean(),
            fpm_stability_mean: self.fpm.stability_mean(),
            transition_consistency_loss: tensor_mse(&out.memory, &target_delta),
            fast_gate_bias,
            fpm_gate_bias,
            fast_retrieval_similarity: out.fast_retrieval_similarity,
            fpm_retrieval_similarity: out.fpm_retrieval_similarity,
            deq_iterations_without_memory,
            deq_residual_without_memory,
            deq_iteration_delta: out.deq_iterations as isize
                - deq_iterations_without_memory as isize,
            deq_residual_delta: out.deq_residual - deq_residual_without_memory,
            deq_iterations: out.deq_iterations,
            deq_residual: out.deq_residual,
            fast_gate_mean: out.fast_gate_mean,
            fpm_gate_mean: out.fpm_gate_mean,
            h_rms: tensor2_rms(&out.h_curr),
            grad_z_rms: train_out
                .as_ref()
                .map_or(0.0, |out| tensor3_rms(&out.grad_z)),
            embed_grad_rms,
            deq_residual_loss,
            state_update_loss,
            memory_projection_loss,
            fast_retrieval_loss,
            fpm_retrieval_loss,
            fused_memory_loss,
            projected_query_similarity: out.projection_diagnostics.projected_query_similarity,
            projected_key_similarity: out.projection_diagnostics.projected_key_similarity,
            projected_value_rms: out.projection_diagnostics.projected_value_rms,
            routing_entropy: out.routing_diagnostics.mean_routing_entropy,
            slot_utilization: out.routing_diagnostics.slot_utilization.clone(),
            slot_collapse_ratio: out.routing_diagnostics.max_slot_collapse_ratio,
            cross_read_sharpness: out.routing_diagnostics.attention_sharpness,
        };
        BlockTrainStepOutput {
            h_curr: out.h_curr,
            metrics,
        }
    }
}

pub fn next_token_targets(tokens: &[u32], vocab: usize) -> Vec<u32> {
    tokens
        .iter()
        .map(|tok| ((*tok as usize + 1) % vocab.max(1)) as u32)
        .collect()
}

pub fn block_cross_entropy_loss(logits: &Tensor3, targets: &[u32]) -> f32 {
    assert_eq!(targets.len(), logits.b * logits.k);
    let mut loss = 0.0;
    let mut n = 0usize;
    for b in 0..logits.b {
        for k in 0..logits.k {
            let target = targets[b * logits.k + k] as usize % logits.d.max(1);
            loss += cross_entropy_at(logits, b, k, target);
            n += 1;
        }
    }
    loss / n.max(1) as f32
}

fn cross_entropy_at(logits: &Tensor3, b: usize, k: usize, target: usize) -> f32 {
    let mut max_logit = f32::NEG_INFINITY;
    for v in 0..logits.d {
        max_logit = max_logit.max(logits.get(b, k, v));
    }
    let mut denom = 0.0;
    for v in 0..logits.d {
        denom += (logits.get(b, k, v) - max_logit).exp();
    }
    -(logits.get(b, k, target % logits.d) - max_logit - denom.max(1.0e-8).ln())
}

pub fn tensor2_rms(t: &Tensor2) -> f32 {
    rms(&t.data)
}

pub fn tensor3_rms(t: &Tensor3) -> f32 {
    rms(&t.data)
}

fn expand_delta_to_tokens(h_prev: &Tensor2, h_curr: &Tensor2, token_count: usize) -> Tensor3 {
    Tensor3::from_fn(h_prev.b, token_count, h_prev.d, |bi, _, di| {
        h_curr.get(bi, di) - h_prev.get(bi, di)
    })
}

fn init_z(x: &Tensor3, h_prev: &Tensor2, memory: &Tensor3) -> Tensor3 {
    Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
        (x.get(bi, ti, di) + h_prev.get(bi, di) + memory.get(bi, ti, di)).tanh()
    })
}

fn retrieve_latent_bank(
    query: &Tensor3,
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    d_model: usize,
    top_k: usize,
    min_cosine: f32,
) -> (Tensor3, RetrievalStats) {
    let (out, _, stats) =
        retrieve_latent_bank_with_indices(query, keys, values, d_model, top_k, min_cosine);
    (out, stats)
}

fn retrieve_latent_bank_with_indices(
    query: &Tensor3,
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    d_model: usize,
    top_k: usize,
    min_cosine: f32,
) -> (Tensor3, Vec<usize>, RetrievalStats) {
    if keys.is_empty() {
        return (
            Tensor3::zeros(query.b, query.k, query.d),
            Vec::new(),
            RetrievalStats::default(),
        );
    }
    let mut out = Tensor3::zeros(query.b, query.k, query.d);
    let mut used = Vec::with_capacity(query.b * query.k);
    let mut sim_sum = 0.0;
    let mut sim_n = 0usize;
    for bi in 0..query.b {
        for ti in 0..query.k {
            let q = query.row(bi, ti);
            let matches = top_cosine(&q, keys, top_k.max(1), min_cosine);
            if matches.is_empty() {
                continue;
            }
            let mut weights = Vec::with_capacity(matches.len());
            let mut weight_sum = 0.0;
            for (idx, sim) in &matches {
                used.push(*idx);
                sim_sum += *sim;
                sim_n += 1;
                let w = (*sim - min_cosine.max(0.0)).max(0.0) + 1.0e-3;
                weights.push(w);
                weight_sum += w;
            }
            for di in 0..d_model {
                let mut mixed = 0.0;
                for ((idx, _), w) in matches.iter().zip(weights.iter()) {
                    mixed += (w / weight_sum.max(1.0e-6)) * values[*idx][di];
                }
                out.set(bi, ti, di, mixed);
            }
        }
    }
    (
        out,
        used,
        RetrievalStats {
            mean_similarity: sim_sum / sim_n.max(1) as f32,
        },
    )
}

fn mean_by<T>(items: &[T], f: impl Fn(&T) -> f32) -> f32 {
    if items.is_empty() {
        return 0.0;
    }
    items.iter().map(f).sum::<f32>() / items.len() as f32
}

fn pairwise_similarity_mean(vectors: &[Vec<f32>]) -> f32 {
    if vectors.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut n = 0usize;
    for i in 0..vectors.len() {
        for j in (i + 1)..vectors.len() {
            sum += cosine(&vectors[i], &vectors[j]).abs();
            n += 1;
        }
    }
    sum / n.max(1) as f32
}

fn top_cosine(
    query: &[f32],
    keys: &[Vec<f32>],
    top_k: usize,
    min_cosine: f32,
) -> Vec<(usize, f32)> {
    let mut scored: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(idx, key)| (idx, cosine(query, key)))
        .filter(|(_, sim)| *sim >= min_cosine)
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    scored.truncate(top_k.max(1));
    scored
}

fn best_cosine(query: &[f32], keys: &[Vec<f32>]) -> Option<(usize, f32)> {
    keys.iter()
        .enumerate()
        .map(|(idx, key)| (idx, cosine(query, key)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let denom = exp.iter().sum::<f32>().max(1.0e-8);
    exp.iter().map(|x| x / denom).collect()
}

fn entropy_of(probs: &[f32]) -> f32 {
    probs
        .iter()
        .filter(|&&p| p > 1.0e-8)
        .map(|&p| -p * p.ln())
        .sum()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na * nb).sqrt().max(1.0e-6)
}

fn normalized(mut v: Vec<f32>) -> Vec<f32> {
    let norm = rms(&v).max(1.0e-6) * (v.len() as f32).sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn vector_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

fn vector_add3(a: &[f32], b: &[f32], c: &[f32]) -> Vec<f32> {
    a.iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, y), z)| x + y + z)
        .collect()
}

fn vector_sub(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

fn vector_scale(a: &[f32], scale: f32) -> Vec<f32> {
    a.iter().map(|x| x * scale).collect()
}

fn concat2(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

fn concat3(a: &[f32], b: &[f32], c: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(a.len() + b.len() + c.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.extend_from_slice(c);
    out
}

fn tensor_mse(a: &Tensor3, b: &Tensor3) -> f32 {
    assert_same_3d(a, b);
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| {
            let diff = x - y;
            diff * diff
        })
        .sum::<f32>()
        / a.data.len().max(1) as f32
}

fn mse_vec(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let diff = x - y;
            diff * diff
        })
        .sum::<f32>()
        / a.len().max(1) as f32
}

fn rms(values: &[f32]) -> f32 {
    (values.iter().map(|x| x * x).sum::<f32>() / values.len().max(1) as f32).sqrt()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f32) -> f32 {
    let p = p.clamp(1.0e-4, 1.0 - 1.0e-4);
    (p / (1.0 - p)).ln()
}

fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn rms_norm(x: f32) -> f32 {
    x.tanh()
}

fn slot_kernel_weight(
    token_idx: usize,
    slot_idx: usize,
    token_count: usize,
    slot_count: usize,
) -> f32 {
    if token_count <= 1 || slot_count <= 1 {
        return 1.0;
    }
    let token_pos = token_idx as f32 / (token_count - 1) as f32;
    let slot_pos = slot_idx as f32 / (slot_count - 1) as f32;
    1.0 / (1.0 + (token_pos - slot_pos).abs() * token_count as f32)
}

fn assert_same_3d(a: &Tensor3, b: &Tensor3) {
    assert_eq!((a.b, a.k, a.d), (b.b, b.k, b.d));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config() -> ArchitectureConfig {
        ArchitectureConfig {
            d_r: 8,
            vocab_size: 32,
            ctx_len: 16,
            max_deq_iters: 6,
            deq_epsilon: 1.0e-3,
            ..ArchitectureConfig::default()
        }
    }

    #[test]
    fn low_rank_projection_updates_under_training() {
        let mut proj = LowRankLinear::new(4, 4, 2, 0.0);
        let input = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let target = vec![vec![0.0, 1.0, 0.0, 0.0]];
        let before = proj.forward_vec(&input[0]);
        for _ in 0..20 {
            proj.train_batch_mse(&input, &target, 0.1);
        }
        let after = proj.forward_vec(&input[0]);
        assert!(mse_vec(&after, &target[0]) < mse_vec(&before, &target[0]));
    }

    #[test]
    fn slot_router_normalizes_routing_weights() {
        let router = SlotRouter::new(3, 4, 2);
        let x = Tensor3::from_fn(1, 5, 4, |_, k, d| (k + d) as f32 * 0.1);
        let memory = Tensor3::zeros(1, 5, 4);
        let h_prev = Tensor2::zeros(1, 4);
        let (_, _, weights, _) = router.route(&x, &memory, &h_prev);
        for ti in 0..weights.k {
            let mut sum = 0.0;
            for si in 0..weights.d {
                sum += weights.get(0, ti, si);
            }
            assert!((sum - 1.0).abs() < 1.0e-4);
        }
    }

    #[test]
    fn cross_read_returns_token_shaped_field() {
        let read = CrossRead::new(4, 2);
        let tokens = Tensor3::from_fn(1, 5, 4, |_, k, d| (k + d) as f32 * 0.1);
        let slots = Tensor3::from_fn(1, 3, 4, |_, s, d| (s + d) as f32 * 0.2);
        let (out, diag) = read.read(&tokens, &slots);
        assert_eq!((out.b, out.k, out.d), (1, 5, 4));
        assert!(diag.attention_sharpness >= 0.0);
    }

    #[test]
    fn forward_block_uses_3d_block_shapes() {
        let config = small_config();
        let mut model = BlockDeqModel::new(&config, 64, 8);
        let h_prev = Tensor2::zeros(2, config.d_r);
        let out = model.forward_block(&[1, 2, 3, 4, 5, 6], 2, 3, &h_prev, true);
        assert_eq!(
            (out.z_star.b, out.z_star.k, out.z_star.d),
            (2, 3, config.d_r)
        );
        assert_eq!(
            (out.logits.b, out.logits.k, out.logits.d),
            (2, 3, config.vocab_size)
        );
        assert_eq!((out.h_curr.b, out.h_curr.d), (2, config.d_r));
        assert_eq!(model.fast_memory.keys.len(), 6);
    }

    #[test]
    fn memory_read_and_write_are_separate_options() {
        let config = small_config();
        let mut model = BlockDeqModel::new(&config, 64, 8);
        let h_prev = Tensor2::zeros(1, config.d_r);
        let tokens = [1, 2, 3, 4];
        let _ = model.forward_block_with_options(&tokens, 1, 4, &h_prev, false, true);
        assert_eq!(model.fast_memory.len(), 4);
        let without_memory = model.forward_block_with_options(&tokens, 1, 4, &h_prev, false, false);
        let with_memory = model.forward_block_with_options(&tokens, 1, 4, &h_prev, true, false);
        assert_ne!(without_memory.memory.data, with_memory.memory.data);
        assert_eq!(model.fast_memory.len(), 4);
    }

    #[test]
    fn fast_memory_eviction_keeps_higher_importance_entries() {
        let mut fast = FastAssociativeMemory::new(2, 2);
        let x = Tensor3::from_fn(1, 1, 2, |_, _, d| if d == 0 { 1.0 } else { 0.0 });
        let z = Tensor3::from_fn(1, 1, 2, |_, _, d| if d == 0 { 0.9 } else { 0.1 });
        let h_prev = Tensor2::zeros(1, 2);
        let h_curr = Tensor2 {
            b: 1,
            d: 2,
            data: vec![0.2, 0.0],
        };
        fast.write_from_block_with_score(
            &x,
            &h_prev,
            &z,
            &h_curr,
            0.1,
            -1.0,
            0,
            FastValueMode::ZDeltaError,
        );
        fast.write_from_block_with_score(
            &x,
            &h_prev,
            &z,
            &h_curr,
            0.1,
            0.5,
            1,
            FastValueMode::ZDeltaError,
        );
        fast.write_from_block_with_score(
            &x,
            &h_prev,
            &z,
            &h_curr,
            0.1,
            0.4,
            2,
            FastValueMode::ZDeltaError,
        );
        assert_eq!(fast.len(), 2);
        assert!(fast.utility_mean() > 0.0);
    }

    #[test]
    fn fpm_operator_application_returns_delta_shape() {
        let mut fast = FastAssociativeMemory::new(8, 2);
        fast.write_projected_entries_with_context(
            vec![vec![1.0, 0.0]],
            vec![vec![0.2, 0.1]],
            vec![vec![1.0, 0.0]],
            0.0,
            1.0,
            0,
        );
        let mut fpm = SlowFpmMemory::new(4, 2, 2);
        fpm.consolidate_from_fast_filtered(&fast, 1.0, 0.0, 0.0, FpmMode::OperatorLowRank, 0.1);
        let query = Tensor3::from_fn(1, 1, 2, |_, _, d| if d == 0 { 1.0 } else { 0.0 });
        let conditioning = query.clone();
        let (out, _) = fpm.retrieve(&query, &conditioning, 1, 0.0, FpmMode::OperatorLowRank);
        assert_eq!((out.b, out.k, out.d), (1, 1, 2));
    }

    #[test]
    fn memory_projection_preserves_delta_magnitude() {
        let projection = MemoryProjection::new(2, 2);
        let x = Tensor3::zeros(1, 1, 2);
        let z = Tensor3::zeros(1, 1, 2);
        let h_prev = Tensor2::zeros(1, 2);
        let h_curr = Tensor2 {
            b: 1,
            d: 2,
            data: vec![0.3, 0.4],
        };
        let projected = projection.project_entries(&x, &h_prev, &z, &h_curr);
        assert!(projected.values[0][0].abs() > 0.0);
        assert!(projected.values[0][1].abs() > 0.0);
    }

    #[test]
    fn slots_mode_returns_token_shaped_logits_and_state() {
        let mut config = small_config();
        config.h_slots = 3;
        let mut model = BlockDeqModel::new(&config, 64, 8);
        let h_prev = Tensor2::zeros(1, config.d_r);
        let train = BlockTrainConfig {
            field_mode: DeqFieldMode::Slots,
            slot_count: 3,
            use_memory: true,
            memory_warmup_writes: 1,
            ..BlockTrainConfig::default()
        };
        let out = model.train_block_step(&[1, 2, 3, 4], 1, 4, &h_prev, 0, &train);
        assert_eq!((out.h_curr.b, out.h_curr.d), (1, config.d_r));
        assert!(out.metrics.loss_pre.is_finite());
        assert!(out.metrics.deq_residual.is_finite());
        assert_eq!(model.slot_count, 3);
        assert_eq!(out.metrics.slot_utilization.len(), 3);
    }

    #[test]
    fn retrieval_can_mix_top_k_entries() {
        let query = Tensor3::from_fn(1, 1, 2, |_, _, d| if d == 0 { 1.0 } else { 0.0 });
        let keys = vec![vec![1.0, 0.0], vec![0.8, 0.2]];
        let values = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let (out, _, stats) = retrieve_latent_bank_with_indices(&query, &keys, &values, 2, 2, 0.0);
        assert!(out.get(0, 0, 0) > 0.0);
        assert!(out.get(0, 0, 1) > 0.0);
        assert!(stats.mean_similarity > 0.5);
    }

    #[test]
    fn train_block_step_returns_metrics_and_next_state() {
        let config = small_config();
        let mut model = BlockDeqModel::new(&config, 64, 8);
        let h_prev = Tensor2::zeros(1, config.d_r);
        let train = BlockTrainConfig {
            use_memory: true,
            memory_warmup_writes: 1,
            ..BlockTrainConfig::default()
        };
        let out = model.train_block_step(&[1, 2, 3, 4], 1, 4, &h_prev, 0, &train);
        assert_eq!((out.h_curr.b, out.h_curr.d), (1, config.d_r));
        assert!(out.metrics.loss_pre.is_finite());
        assert!(out.metrics.loss_post.is_finite());
        assert!(out.metrics.memory_written);
        assert_eq!(out.metrics.fast_entries, 4);
    }

    #[test]
    fn depthwise_causal_mixer_uses_only_past_positions() {
        let mixer = DeqMixer::new(2, DeqMixerMode::DepthwiseConv);
        let u = Tensor3::from_fn(1, 3, 2, |_, k, d| if k == 0 && d == 0 { 1.0 } else { 0.0 });
        let mixed = mixer.forward(&u);
        assert!(mixed.get(0, 1, 0) > 0.0);
        assert!(mixed.get(0, 2, 0) > 0.0);
        assert_eq!(mixed.get(0, 0, 1), 0.0);
    }

    #[test]
    fn h_curr_updates_once_per_block_from_last_position() {
        let update = RecurrentStateUpdate::new();
        let h_prev = Tensor2::zeros(1, 2);
        let z = Tensor3::from_fn(1, 4, 2, |_, k, d| (10 * k + d) as f32 * 0.01);
        let summary = z.last_position();
        let h_curr = update.forward(&h_prev, &summary);
        assert_eq!(summary.get(0, 0), z.get(0, 3, 0));
        assert_ne!(h_curr.get(0, 0), 0.0);
    }

    #[test]
    fn state_update_training_reduces_summary_loss() {
        let mut update = RecurrentStateUpdate::new();
        let h_prev = Tensor2::zeros(1, 3);
        let summary = Tensor2 {
            b: 1,
            d: 3,
            data: vec![0.4, -0.2, 0.1],
        };
        let before = update.summary_loss(&h_prev, &summary);
        for _ in 0..20 {
            update.train_toward_summary(&h_prev, &summary, 0.1);
        }
        let after = update.summary_loss(&h_prev, &summary);
        assert!(after < before, "before={before} after={after}");
    }

    #[test]
    fn deq_transition_residual_training_runs() {
        let mut deq = BlockDeq::new(4, 4, 1.0e-4, DeqMixerMode::DepthwiseConv);
        let x = Tensor3::from_fn(1, 3, 4, |_, k, d| (k + d) as f32 * 0.01);
        let h_prev = Tensor2::zeros(1, 4);
        let memory = Tensor3::zeros(1, 3, 4);
        let solved = deq.solve(&x, &h_prev, &memory);
        let loss = deq.train_transition_residual(&x, &h_prev, &memory, &solved.z_star, 0.01);
        assert!(loss.is_finite());
    }

    #[test]
    fn decoder_cross_entropy_training_reduces_loss() {
        let mut decoder = Decoder::new(4, 3);
        let z = Tensor3::from_fn(1, 4, 3, |_, k, d| if k % 3 == d { 1.0 } else { 0.0 });
        let targets = [0, 1, 2, 3];
        let before = decoder.train_cross_entropy(&z, &targets, 0.0);
        for _ in 0..80 {
            decoder.train_cross_entropy(&z, &targets, 0.5);
        }
        let after = decoder.train_cross_entropy(&z, &targets, 0.0);
        assert!(
            after.loss < before.loss,
            "before={} after={}",
            before.loss,
            after.loss
        );
    }

    #[test]
    fn embedding_straight_through_updates_table() {
        let mut embed = TokenEmbedding::new(8, 4);
        let before = embed.table.clone();
        let grad = Tensor3::from_fn(1, 2, 4, |_, _, d| if d == 0 { 0.5 } else { 0.0 });
        let rms = embed.train_straight_through(&[1, 2], &grad, 0.1);
        assert!(rms > 0.0);
        assert_ne!(before, embed.table);
    }
}
