use aideen_core::state::ArchitectureConfig;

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

    pub fn get(&self, b: usize, d: usize) -> f32 {
        self.data[b * self.d + d]
    }

    pub fn set(&mut self, b: usize, d: usize, value: f32) {
        self.data[b * self.d + d] = value;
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

    pub fn last_position(&self) -> Tensor2 {
        let mut out = Tensor2::zeros(self.b, self.d);
        for bi in 0..self.b {
            for di in 0..self.d {
                out.set(bi, di, self.get(bi, self.k - 1, di));
            }
        }
        out
    }

    fn add_scaled(&self, other: &Self, scale: f32) -> Self {
        assert_same_3d(self, other);
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + scale * b)
            .collect();
        Self {
            b: self.b,
            k: self.k,
            d: self.d,
            data,
        }
    }

    fn residual_rms(&self, other: &Self) -> f32 {
        assert_same_3d(self, other);
        let ss = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| {
                let diff = a - b;
                diff * diff
            })
            .sum::<f32>();
        (ss / self.data.len().max(1) as f32).sqrt()
    }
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
    pub memory: Tensor3,
    pub z_star: Tensor3,
    pub solve_x: Tensor3,
    pub solve_memory: Tensor3,
    pub solve_z: Tensor3,
    pub deq_iterations: usize,
    pub deq_residual: f32,
    pub fast_gate_mean: f32,
    pub fpm_gate_mean: f32,
    pub fast_retrieval_similarity: f32,
    pub fpm_retrieval_similarity: f32,
}

#[derive(Clone, Debug)]
pub struct BlockTrainConfig {
    pub field_mode: DeqFieldMode,
    pub use_memory: bool,
    pub use_fpm_memory: bool,
    pub train_decoder: bool,
    pub train_embedding: bool,
    pub train_deq_transition: bool,
    pub train_state_update: bool,
    pub train_memory_projection: bool,
    pub decoder_lr: f32,
    pub embed_lr: f32,
    pub deq_lr: f32,
    pub state_lr: f32,
    pub memory_projection_lr: f32,
    pub gate_lr: f32,
    pub memory_warmup_writes: usize,
    pub memory_write_min_utility: f32,
    pub memory_retrieval_top_k: usize,
    pub memory_retrieval_min_cosine: f32,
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
            use_memory: false,
            use_fpm_memory: false,
            train_decoder: true,
            train_embedding: true,
            train_deq_transition: true,
            train_state_update: true,
            train_memory_projection: true,
            decoder_lr: 0.25,
            embed_lr: 0.05,
            deq_lr: 0.01,
            state_lr: 0.05,
            memory_projection_lr: 0.01,
            gate_lr: 0.2,
            memory_warmup_writes: 1,
            memory_write_min_utility: 0.0,
            memory_retrieval_top_k: 1,
            memory_retrieval_min_cosine: 0.0,
            fpm_min_usage: 1.0,
            fpm_min_utility: 1.0e-6,
            fpm_min_stability: 0.0,
            fpm_consolidate_every: 2,
            value_mode: FastValueMode::DeltaH,
            consolidate_fpm: false,
        }
    }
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

#[derive(Clone, Debug)]
pub struct MemoryProjection {
    q_x: f32,
    q_h: f32,
    k_h: f32,
    k_x: f32,
    k_z: f32,
    v_z: f32,
    v_delta_h: f32,
    v_delta_z: f32,
}

impl MemoryProjection {
    pub fn new() -> Self {
        Self {
            q_x: 0.5,
            q_h: 0.5,
            k_h: 0.5,
            k_x: 0.25,
            k_z: 0.25,
            v_z: 0.0,
            v_delta_h: 1.0,
            v_delta_z: 0.0,
        }
    }

    pub fn query(&self, x: &Tensor3, h_prev: &Tensor2) -> Tensor3 {
        Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
            self.q_x * x.get(bi, ti, di) + self.q_h * h_prev.get(bi, di)
        })
    }

    pub fn project_entries(
        &self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        assert_eq!(x.b, z_star.b);
        assert_eq!(x.k, z_star.k);
        assert_eq!(x.d, z_star.d);
        let mut keys = Vec::with_capacity(x.b * x.k);
        let mut values = Vec::with_capacity(x.b * x.k);
        for bi in 0..x.b {
            for ti in 0..x.k {
                let mut key = vec![0.0; x.d];
                let mut value = vec![0.0; x.d];
                for di in 0..x.d {
                    let hp = h_prev.get(bi, di);
                    let hc = h_curr.get(bi, di);
                    let z = z_star.get(bi, ti, di);
                    let x_val = x.get(bi, ti, di);
                    let delta_h = hc - hp;
                    let delta_z = z - x_val;
                    key[di] = self.k_h * hp + self.k_x * x_val + self.k_z * z;
                    value[di] = self.v_z * z + self.v_delta_h * delta_h + self.v_delta_z * delta_z;
                }
                keys.push(normalized(key));
                values.push(value);
            }
        }
        (keys, values)
    }

    pub fn transition_loss(
        &self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
    ) -> f32 {
        let (_, values) = self.project_entries(x, h_prev, z_star, h_curr);
        let mut ss = 0.0;
        let mut n = 0usize;
        for bi in 0..x.b {
            for ti in 0..x.k {
                let entry = bi * x.k + ti;
                for di in 0..x.d {
                    let expected = h_curr.get(bi, di) - h_prev.get(bi, di);
                    let diff = values[entry][di] - expected;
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
        let base_loss = self.transition_loss(x, h_prev, z_star, h_curr);
        let eps = 1.0e-3;
        let base = self.params();
        let mut grad = [0.0f32; 8];
        for i in 0..grad.len() {
            let mut plus = base;
            plus[i] += eps;
            self.set_params(plus);
            let plus_loss = self.transition_loss(x, h_prev, z_star, h_curr);
            grad[i] = (plus_loss - base_loss) / eps;
        }
        let mut next = base;
        for i in 0..next.len() {
            next[i] = (next[i] - lr * grad[i].clamp(-1.0, 1.0)).clamp(-2.0, 2.0);
        }
        self.set_params(next);
        base_loss
    }

    fn params(&self) -> [f32; 8] {
        [
            self.q_x,
            self.q_h,
            self.k_h,
            self.k_x,
            self.k_z,
            self.v_z,
            self.v_delta_h,
            self.v_delta_z,
        ]
    }

    fn set_params(&mut self, params: [f32; 8]) {
        self.q_x = params[0];
        self.q_h = params[1];
        self.k_h = params[2];
        self.k_x = params[3];
        self.k_z = params[4];
        self.v_z = params[5];
        self.v_delta_h = params[6];
        self.v_delta_z = params[7];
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
pub struct FastAssociativeMemory {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    meta: Vec<FastMemoryMeta>,
    max_entries: usize,
    d_model: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RetrievalStats {
    pub mean_similarity: f32,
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

impl FastAssociativeMemory {
    pub fn new(max_entries: usize, d_model: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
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
        assert_eq!(x.b, z_star.b);
        assert_eq!(x.k, z_star.k);
        assert_eq!(x.d, z_star.d);
        for bi in 0..x.b {
            for ti in 0..x.k {
                let mut key = vec![0.0; x.d];
                let mut value = vec![0.0; x.d];
                for di in 0..x.d {
                    let hp = h_prev.get(bi, di);
                    let hc = h_curr.get(bi, di);
                    let z = z_star.get(bi, ti, di);
                    let x_val = x.get(bi, ti, di);
                    let delta_h = hc - hp;
                    let delta_z = z - x_val;
                    key[di] = 0.5 * hp + 0.25 * x.get(bi, ti, di) + 0.25 * z;
                    value[di] = match value_mode {
                        FastValueMode::Z => z,
                        FastValueMode::DeltaH => delta_h,
                        FastValueMode::ZDelta => 0.55 * z + 0.45 * delta_h,
                        FastValueMode::ZDeltaError => 0.45 * z + 0.35 * delta_h + 0.20 * delta_z,
                    };
                }
                let key = normalized(key);
                let stability = cosine(&key, &value).abs();
                self.keys.push(key);
                self.values.push(value);
                self.meta.push(FastMemoryMeta {
                    age: 0.0,
                    usage_count: 1.0,
                    last_used_step: step,
                    surprise,
                    loss_improvement,
                    stability,
                });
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
        assert_eq!(keys.len(), values.len());
        for (key, value) in keys.into_iter().zip(values.into_iter()) {
            assert_eq!(key.len(), self.d_model);
            assert_eq!(value.len(), self.d_model);
            let stability = cosine(&key, &value).abs();
            self.keys.push(normalized(key));
            self.values.push(value);
            self.meta.push(FastMemoryMeta {
                age: 0.0,
                usage_count: 1.0,
                last_used_step: step,
                surprise,
                loss_improvement,
                stability,
            });
        }
        self.evict_to_capacity(step);
    }

    pub fn usage_mean(&self) -> f32 {
        mean_by(&self.meta, |m| m.usage_count)
    }

    pub fn utility_mean(&self) -> f32 {
        mean_by(&self.meta, |m| m.loss_improvement)
    }

    pub fn key_similarity_mean(&self) -> f32 {
        if self.keys.len() < 2 {
            return 0.0;
        }
        let mut sum = 0.0;
        let mut n = 0usize;
        for i in 0..self.keys.len() {
            for j in (i + 1)..self.keys.len() {
                sum += cosine(&self.keys[i], &self.keys[j]).abs();
                n += 1;
            }
        }
        sum / n.max(1) as f32
    }

    fn evict_to_capacity(&mut self, step: usize) {
        while self.keys.len() > self.max_entries {
            let Some((idx, _)) = self
                .meta
                .iter()
                .enumerate()
                .map(|(idx, meta)| (idx, self.importance(meta, step)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            else {
                break;
            };
            self.keys.remove(idx);
            self.values.remove(idx);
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
    ) -> impl Iterator<Item = (&Vec<f32>, &Vec<f32>, &FastMemoryMeta)> {
        self.keys
            .iter()
            .zip(self.values.iter())
            .zip(self.meta.iter())
            .filter_map(move |((key, value), meta)| {
                (meta.usage_count >= min_usage
                    && meta.loss_improvement >= min_utility
                    && meta.stability >= min_stability)
                    .then_some((key, value, meta))
            })
    }
}

fn mean_by<T>(items: &[T], f: impl Fn(&T) -> f32) -> f32 {
    if items.is_empty() {
        return 0.0;
    }
    items.iter().map(f).sum::<f32>() / items.len() as f32
}

#[derive(Clone, Debug)]
pub struct SlowFpmMemory {
    proto_keys: Vec<Vec<f32>>,
    proto_values: Vec<Vec<f32>>,
    usage: Vec<f32>,
    stability: Vec<f32>,
    max_prototypes: usize,
    d_model: usize,
}

impl SlowFpmMemory {
    pub fn new(max_prototypes: usize, d_model: usize) -> Self {
        Self {
            proto_keys: Vec::new(),
            proto_values: Vec::new(),
            usage: Vec::new(),
            stability: Vec::new(),
            max_prototypes,
            d_model,
        }
    }

    pub fn retrieve(
        &self,
        query: &Tensor3,
        top_k: usize,
        min_cosine: f32,
    ) -> (Tensor3, RetrievalStats) {
        retrieve_latent_bank(
            query,
            &self.proto_keys,
            &self.proto_values,
            self.d_model,
            top_k,
            min_cosine,
        )
    }

    pub fn len(&self) -> usize {
        self.proto_keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.proto_keys.is_empty()
    }

    pub fn consolidate_from_fast(&mut self, fast: &FastAssociativeMemory) {
        self.consolidate_from_fast_filtered(fast, 0.0, f32::NEG_INFINITY, 0.0);
    }

    pub fn consolidate_from_fast_filtered(
        &mut self,
        fast: &FastAssociativeMemory,
        min_usage: f32,
        min_utility: f32,
        min_stability: f32,
    ) {
        for (key, value, meta) in fast.useful_entries(min_usage, min_utility, min_stability) {
            if self.proto_keys.len() < self.max_prototypes {
                self.proto_keys.push(key.clone());
                self.proto_values.push(value.clone());
                self.usage.push(meta.usage_count.max(1.0));
                self.stability.push(meta.stability);
                continue;
            }
            if let Some((idx, _)) = best_cosine(key, &self.proto_keys) {
                self.usage[idx] += meta.usage_count.max(1.0);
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
            }
        }
    }

    pub fn usage_mean(&self) -> f32 {
        if self.usage.is_empty() {
            return 0.0;
        }
        self.usage.iter().sum::<f32>() / self.usage.len() as f32
    }

    pub fn stability_mean(&self) -> f32 {
        if self.stability.is_empty() {
            return 0.0;
        }
        self.stability.iter().sum::<f32>() / self.stability.len() as f32
    }
}

#[derive(Clone, Debug)]
pub struct MemoryFusion {
    fast_x: f32,
    fast_h: f32,
    fast_mem: f32,
    fast_bias: f32,
    fpm_x: f32,
    fpm_h: f32,
    fpm_mem: f32,
    fpm_bias: f32,
    pub last_fast_gate_mean: f32,
    pub last_fpm_gate_mean: f32,
}

impl MemoryFusion {
    pub fn new() -> Self {
        Self {
            fast_x: 0.5,
            fast_h: 0.25,
            fast_mem: 1.0,
            fast_bias: 0.0,
            fpm_x: 0.25,
            fpm_h: 0.25,
            fpm_mem: 1.0,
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
            for ti in 0..x.k {
                for di in 0..x.d {
                    let xf = x.get(bi, ti, di);
                    let hf = h_prev.get(bi, di);
                    let fast = r_fast.get(bi, ti, di);
                    let fpm = r_fpm.get(bi, ti, di);
                    let g_fast = sigmoid(
                        self.fast_bias + self.fast_x * xf + self.fast_h * hf + self.fast_mem * fast,
                    );
                    let g_fpm = sigmoid(
                        self.fpm_bias + self.fpm_x * xf + self.fpm_h * hf + self.fpm_mem * fpm,
                    );
                    out.set(bi, ti, di, g_fast * fast + g_fpm * fpm);
                    fast_sum += g_fast;
                    fpm_sum += g_fpm;
                    n += 1.0;
                }
            }
        }
        self.last_fast_gate_mean = fast_sum / n.max(1.0);
        self.last_fpm_gate_mean = fpm_sum / n.max(1.0);
        out
    }

    pub fn apply_utility_feedback(&mut self, utility: f32, lr: f32) {
        let signal = utility.clamp(-1.0, 1.0);
        self.fast_bias = (self.fast_bias + lr * signal).clamp(-4.0, 4.0);
        self.fpm_bias = (self.fpm_bias + 0.5 * lr * signal).clamp(-4.0, 4.0);
        self.fast_mem = (self.fast_mem + 0.25 * lr * signal).clamp(-2.0, 2.0);
        self.fpm_mem = (self.fpm_mem + 0.125 * lr * signal).clamp(-2.0, 2.0);
    }

    pub fn biases(&self) -> (f32, f32) {
        (self.fast_bias, self.fpm_bias)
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
    pub fn new(d_model: usize, max_iter: usize, tol: f32) -> Self {
        Self {
            transition: DeqTransition::new(d_model),
            max_iter,
            tol,
            damping: 0.65,
        }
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
pub struct DeqTransition {
    d_model: usize,
    w_z: f32,
    w_x: f32,
    w_h: f32,
    w_memory: f32,
    w_local: f32,
    w_mixed: f32,
    w_neighbor: f32,
}

impl DeqTransition {
    pub fn new(d_model: usize) -> Self {
        Self {
            d_model,
            w_z: 1.0,
            w_x: 1.0,
            w_h: 1.0,
            w_memory: 1.0,
            w_local: 0.55,
            w_mixed: 0.35,
            w_neighbor: 0.10,
        }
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
        let mixed = CausalMixer::forward(&u);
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
pub struct CausalMixer;

impl CausalMixer {
    pub fn forward(u: &Tensor3) -> Tensor3 {
        Tensor3::from_fn(u.b, u.k, u.d, |bi, ti, di| {
            let mut acc = 0.0;
            let mut norm = 0.0;
            for past in 0..=ti {
                let dist = (ti - past) as f32;
                let weight = 1.0 / (1.0 + dist);
                acc += weight * u.get(bi, past, di);
                norm += weight;
            }
            acc / norm.max(1.0e-6)
        })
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
    pub deq: BlockDeq,
    pub state_update: RecurrentStateUpdate,
    pub decoder: Decoder,
    pub slot_count: usize,
}

impl BlockDeqModel {
    pub fn new(config: &ArchitectureConfig, fast_entries: usize, fpm_prototypes: usize) -> Self {
        Self {
            embed: TokenEmbedding::new(config.vocab_size, config.d_r),
            memory_projection: MemoryProjection::new(),
            fast_memory: FastAssociativeMemory::new(fast_entries, config.d_r),
            fpm: SlowFpmMemory::new(fpm_prototypes, config.d_r),
            fusion: MemoryFusion::new(),
            deq: BlockDeq::new(config.d_r, config.max_deq_iters, config.deq_epsilon),
            state_update: RecurrentStateUpdate::new(),
            decoder: Decoder::new(config.vocab_size, config.d_r),
            slot_count: config.h_slots.max(1),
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
        use_fast_memory: bool,
        use_fpm_memory: bool,
        write_memory: bool,
        retrieval_top_k: usize,
        retrieval_min_cosine: f32,
        step: usize,
    ) -> ModelBlockOutput {
        assert_eq!(h_prev.b, batch);
        let x = self.embed.forward(tokens, batch, block_len);
        let q = self.memory_projection.query(&x, h_prev);
        let (r_fast, fast_retrieval) = if use_fast_memory {
            self.fast_memory
                .retrieve_and_touch(&q, step, retrieval_top_k, retrieval_min_cosine)
        } else {
            (
                Tensor3::zeros(batch, block_len, x.d),
                RetrievalStats::default(),
            )
        };
        let (r_fpm, fpm_retrieval) = if use_fpm_memory {
            self.fpm.retrieve(&q, retrieval_top_k, retrieval_min_cosine)
        } else {
            (
                Tensor3::zeros(batch, block_len, x.d),
                RetrievalStats::default(),
            )
        };
        let memory = self.fusion.forward(&x, h_prev, &r_fast, &r_fpm);
        let (solve_x, solve_memory, solve_z, z_star, summary, deq_iterations, deq_residual) =
            match field_mode {
                DeqFieldMode::Block => {
                    let deq_out = self.deq.solve(&x, h_prev, &memory);
                    let summary = deq_out.z_star.last_position();
                    (
                        x.clone(),
                        memory.clone(),
                        deq_out.z_star.clone(),
                        deq_out.z_star,
                        summary,
                        deq_out.iterations,
                        deq_out.residual,
                    )
                }
                DeqFieldMode::Slots => {
                    let slot_x = project_tokens_to_slots(&x, &memory, h_prev, self.slot_count);
                    let slot_memory =
                        project_tokens_to_slots(&memory, &memory, h_prev, self.slot_count);
                    let deq_out = self.deq.solve(&slot_x, h_prev, &slot_memory);
                    let token_z = cross_read_tokens_from_slots(&x, &deq_out.z_star);
                    let summary = mean_positions(&deq_out.z_star);
                    (
                        slot_x,
                        slot_memory,
                        deq_out.z_star,
                        token_z,
                        summary,
                        deq_out.iterations,
                        deq_out.residual,
                    )
                }
            };
        let logits = self.decoder.forward(&z_star);
        let h_curr = self.state_update.forward(h_prev, &summary);
        if write_memory {
            let (keys, values) = self
                .memory_projection
                .project_entries(&x, h_prev, &z_star, &h_curr);
            self.fast_memory
                .write_projected_entries(keys, values, 0.0, 0.0, step);
        }
        ModelBlockOutput {
            logits,
            h_curr,
            x,
            memory,
            z_star,
            solve_x,
            solve_memory,
            solve_z,
            deq_iterations,
            deq_residual,
            fast_gate_mean: self.fusion.last_fast_gate_mean,
            fpm_gate_mean: self.fusion.last_fpm_gate_mean,
            fast_retrieval_similarity: fast_retrieval.mean_similarity,
            fpm_retrieval_similarity: fpm_retrieval.mean_similarity,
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
        let targets = next_token_targets(tokens, self.decoder.vocab_size);
        let any_memory_enabled = train.use_memory || train.use_fpm_memory;
        let ablated_without_memory = if any_memory_enabled {
            Some(self.forward_block_with_options_at_step(
                tokens,
                batch,
                block_len,
                h_prev,
                train.field_mode,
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
        let memory_written = train.use_memory
            && (step < train.memory_warmup_writes
                || memory_utility >= train.memory_write_min_utility);
        if memory_written {
            let (keys, values) =
                self.memory_projection
                    .project_entries(&out.x, h_prev, &out.z_star, &out.h_curr);
            self.fast_memory
                .write_projected_entries(keys, values, loss_pre, memory_utility, step);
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
            transition_consistency_loss: transition_consistency_loss(
                &out.memory,
                h_prev,
                &out.h_curr,
            ),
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
    let ss = t.data.iter().map(|x| x * x).sum::<f32>();
    (ss / t.data.len().max(1) as f32).sqrt()
}

pub fn tensor3_rms(t: &Tensor3) -> f32 {
    let ss = t.data.iter().map(|x| x * x).sum::<f32>();
    (ss / t.data.len().max(1) as f32).sqrt()
}

fn transition_consistency_loss(memory: &Tensor3, h_prev: &Tensor2, h_curr: &Tensor2) -> f32 {
    assert_eq!(memory.b, h_prev.b);
    assert_eq!(h_prev.b, h_curr.b);
    assert_eq!(memory.d, h_prev.d);
    assert_eq!(h_prev.d, h_curr.d);
    let mut ss = 0.0;
    let mut n = 0usize;
    for bi in 0..memory.b {
        for ti in 0..memory.k {
            for di in 0..memory.d {
                let expected_delta = h_curr.get(bi, di) - h_prev.get(bi, di);
                let diff = memory.get(bi, ti, di) - expected_delta;
                ss += diff * diff;
                n += 1;
            }
        }
    }
    ss / n.max(1) as f32
}

fn init_z(x: &Tensor3, h_prev: &Tensor2, memory: &Tensor3) -> Tensor3 {
    Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
        (x.get(bi, ti, di) + h_prev.get(bi, di) + memory.get(bi, ti, di)).tanh()
    })
}

fn project_tokens_to_slots(
    x: &Tensor3,
    memory: &Tensor3,
    h_prev: &Tensor2,
    slot_count: usize,
) -> Tensor3 {
    let slots = slot_count.max(1);
    Tensor3::from_fn(x.b, slots, x.d, |bi, si, di| {
        let mut acc = 0.0;
        let mut norm = 0.0;
        for ti in 0..x.k {
            let w = slot_kernel_weight(ti, si, x.k, slots);
            acc += w * (0.65 * x.get(bi, ti, di) + 0.35 * memory.get(bi, ti, di));
            norm += w;
        }
        let pooled = acc / norm.max(1.0e-6);
        (pooled + 0.25 * h_prev.get(bi, di)).tanh()
    })
}

fn cross_read_tokens_from_slots(x: &Tensor3, slots: &Tensor3) -> Tensor3 {
    Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
        let mut weight_sum = 0.0;
        let mut acc = 0.0;
        for si in 0..slots.k {
            let sim = cosine_token_slot(x, slots, bi, ti, si).max(0.0);
            let pos = slot_kernel_weight(ti, si, x.k, slots.k);
            let w = sim + 0.25 * pos + 1.0e-3;
            acc += w * slots.get(bi, si, di);
            weight_sum += w;
        }
        0.35 * x.get(bi, ti, di) + 0.65 * (acc / weight_sum.max(1.0e-6))
    })
}

fn mean_positions(t: &Tensor3) -> Tensor2 {
    let mut out = Tensor2::zeros(t.b, t.d);
    for bi in 0..t.b {
        for di in 0..t.d {
            let mut acc = 0.0;
            for pi in 0..t.k {
                acc += t.get(bi, pi, di);
            }
            out.set(bi, di, acc / t.k.max(1) as f32);
        }
    }
    out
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

fn cosine_token_slot(
    x: &Tensor3,
    slots: &Tensor3,
    b: usize,
    token_idx: usize,
    slot_idx: usize,
) -> f32 {
    let mut dot = 0.0;
    let mut nx = 0.0;
    let mut ns = 0.0;
    for di in 0..x.d {
        let xv = x.get(b, token_idx, di);
        let sv = slots.get(b, slot_idx, di);
        dot += xv * sv;
        nx += xv * xv;
        ns += sv * sv;
    }
    dot / (nx * ns).sqrt().max(1.0e-6)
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
            let mut q = vec![0.0; d_model];
            for (d, qd) in q.iter_mut().enumerate().take(d_model) {
                *qd = query.get(bi, ti, d);
            }
            let matches = top_cosine(&q, keys, top_k.max(1), min_cosine);
            if matches.is_empty() {
                continue;
            }
            for (idx, sim) in &matches {
                used.push(*idx);
                sim_sum += *sim;
                sim_n += 1;
            }
            let sim_floor = min_cosine.max(0.0);
            let mut weight_sum = 0.0;
            let mut weights = Vec::with_capacity(matches.len());
            for (_, sim) in &matches {
                let w = (*sim - sim_floor).max(0.0) + 1.0e-3;
                weights.push(w);
                weight_sum += w;
            }
            for di in 0..query.d {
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

fn best_cosine(query: &[f32], keys: &[Vec<f32>]) -> Option<(usize, f32)> {
    keys.iter()
        .enumerate()
        .map(|(idx, key)| (idx, cosine(query, key)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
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
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(top_k.max(1));
    scored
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
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1.0e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_norm(x: f32) -> f32 {
    x.tanh()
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
    fn fpm_consolidation_filters_unhelpful_fast_traces() {
        let mut fast = FastAssociativeMemory::new(8, 2);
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
            -0.5,
            0,
            FastValueMode::ZDeltaError,
        );

        let mut fpm = SlowFpmMemory::new(4, 2);
        fpm.consolidate_from_fast_filtered(&fast, 1.0, 1.0e-6, 0.0);
        assert_eq!(fpm.len(), 0);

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
        fpm.consolidate_from_fast_filtered(&fast, 1.0, 1.0e-6, 0.0);
        assert!(fpm.len() > 0);
    }

    #[test]
    fn memory_gate_feedback_closes_on_negative_utility() {
        let mut fusion = MemoryFusion::new();
        let before = fusion.biases();
        fusion.apply_utility_feedback(-0.5, 0.2);
        let after = fusion.biases();

        assert!(after.0 < before.0);
        assert!(after.1 < before.1);
    }

    #[test]
    fn memory_projection_preserves_delta_magnitude() {
        let projection = MemoryProjection::new();
        let x = Tensor3::zeros(1, 1, 2);
        let z = Tensor3::zeros(1, 1, 2);
        let h_prev = Tensor2::zeros(1, 2);
        let h_curr = Tensor2 {
            b: 1,
            d: 2,
            data: vec![0.3, 0.4],
        };

        let (_, values) = projection.project_entries(&x, &h_prev, &z, &h_curr);

        assert!((values[0][0] - 0.3).abs() < 1.0e-6);
        assert!((values[0][1] - 0.4).abs() < 1.0e-6);
    }

    #[test]
    fn slots_mode_returns_token_shaped_logits_and_state() {
        let mut config = small_config();
        config.h_slots = 3;
        let mut model = BlockDeqModel::new(&config, 64, 8);
        let h_prev = Tensor2::zeros(1, config.d_r);
        let train = BlockTrainConfig {
            field_mode: DeqFieldMode::Slots,
            use_memory: true,
            memory_warmup_writes: 1,
            ..BlockTrainConfig::default()
        };

        let out = model.train_block_step(&[1, 2, 3, 4], 1, 4, &h_prev, 0, &train);

        assert_eq!((out.h_curr.b, out.h_curr.d), (1, config.d_r));
        assert!(out.metrics.loss_pre.is_finite());
        assert!(out.metrics.deq_residual.is_finite());
        assert_eq!(model.slot_count, 3);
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
    fn causal_mixer_couples_previous_positions() {
        let u = Tensor3::from_fn(1, 3, 2, |_, k, d| if k == 0 && d == 0 { 1.0 } else { 0.0 });
        let mixed = CausalMixer::forward(&u);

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
        let mut deq = BlockDeq::new(4, 4, 1.0e-4);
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
        assert_eq!((after.grad_z.b, after.grad_z.k, after.grad_z.d), (1, 4, 3));
    }

    #[test]
    fn embedding_straight_through_updates_token_rows() {
        let mut embed = TokenEmbedding::new(8, 4);
        let before = embed.forward(&[2, 2], 1, 2);
        let grad = Tensor3::from_fn(1, 2, 4, |_, _, d| if d == 0 { 0.5 } else { 0.0 });
        let grad_rms = embed.train_straight_through(&[2, 2], &grad, 0.1);
        let after = embed.forward(&[2, 2], 1, 2);

        assert!(grad_rms > 0.0);
        assert!(after.get(0, 0, 0) < before.get(0, 0, 0));
        assert_eq!(after.get(0, 0, 1), before.get(0, 0, 1));
    }
}
