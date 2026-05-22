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
    pub deq_iterations: usize,
    pub deq_residual: f32,
    pub fast_gate_mean: f32,
    pub fpm_gate_mean: f32,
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
    max_entries: usize,
    d_model: usize,
}

impl FastAssociativeMemory {
    pub fn new(max_entries: usize, d_model: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            max_entries,
            d_model,
        }
    }

    pub fn retrieve(&self, query: &Tensor3) -> Tensor3 {
        retrieve_latent_bank(query, &self.keys, &self.values, self.d_model)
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
                    key[di] = 0.5 * hp + 0.25 * x.get(bi, ti, di) + 0.25 * z;
                    value[di] = 0.5 * z + 0.5 * (hc - hp);
                }
                self.keys.push(normalized(key));
                self.values.push(normalized(value));
            }
        }
        if self.keys.len() > self.max_entries {
            let drop = self.keys.len() - self.max_entries;
            self.keys.drain(0..drop);
            self.values.drain(0..drop);
        }
    }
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

    pub fn retrieve(&self, query: &Tensor3) -> Tensor3 {
        retrieve_latent_bank(query, &self.proto_keys, &self.proto_values, self.d_model)
    }

    pub fn len(&self) -> usize {
        self.proto_keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.proto_keys.is_empty()
    }

    pub fn consolidate_from_fast(&mut self, fast: &FastAssociativeMemory) {
        for (key, value) in fast.keys.iter().zip(fast.values.iter()) {
            if self.proto_keys.len() < self.max_prototypes {
                self.proto_keys.push(key.clone());
                self.proto_values.push(value.clone());
                self.usage.push(1.0);
                self.stability.push(1.0);
                continue;
            }
            if let Some((idx, _)) = best_cosine(key, &self.proto_keys) {
                self.usage[idx] += 1.0;
                let alpha = 1.0 / self.usage[idx].max(1.0);
                for d in 0..self.d_model {
                    self.proto_keys[idx][d] =
                        (1.0 - alpha) * self.proto_keys[idx][d] + alpha * key[d];
                    self.proto_values[idx][d] =
                        (1.0 - alpha) * self.proto_values[idx][d] + alpha * value[d];
                }
                self.proto_keys[idx] = normalized(std::mem::take(&mut self.proto_keys[idx]));
                self.proto_values[idx] = normalized(std::mem::take(&mut self.proto_values[idx]));
                self.stability[idx] =
                    self.stability[idx].max(cosine(value, &self.proto_values[idx]));
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemoryFusion {
    fast_bias: f32,
    fpm_bias: f32,
    pub last_fast_gate_mean: f32,
    pub last_fpm_gate_mean: f32,
}

impl MemoryFusion {
    pub fn new() -> Self {
        Self {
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
            for ti in 0..x.k {
                for di in 0..x.d {
                    let xf = x.get(bi, ti, di);
                    let hf = h_prev.get(bi, di);
                    let fast = r_fast.get(bi, ti, di);
                    let fpm = r_fpm.get(bi, ti, di);
                    let g_fast = sigmoid(self.fast_bias + 0.5 * xf + 0.25 * hf + fast);
                    let g_fpm = sigmoid(self.fpm_bias + 0.25 * xf + 0.25 * hf + fpm);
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
}

#[derive(Clone, Debug)]
pub struct DeqTransition {
    d_model: usize,
}

impl DeqTransition {
    pub fn new(d_model: usize) -> Self {
        Self { d_model }
    }

    pub fn forward(&self, z: &Tensor3, x: &Tensor3, h_prev: &Tensor2, memory: &Tensor3) -> Tensor3 {
        assert_same_3d(z, x);
        assert_same_3d(z, memory);
        let mut u = Tensor3::zeros(z.b, z.k, z.d);
        for bi in 0..z.b {
            for ti in 0..z.k {
                for di in 0..z.d {
                    let h = h_prev.get(bi, di);
                    let input = z.get(bi, ti, di) + x.get(bi, ti, di) + h + memory.get(bi, ti, di);
                    u.set(bi, ti, di, input);
                }
            }
        }
        let mixed = CausalMixer::forward(&u);
        Tensor3::from_fn(z.b, z.k, z.d, |bi, ti, di| {
            let local = u.get(bi, ti, di);
            let m = mixed.get(bi, ti, di);
            let neighbor = mixed.get(bi, ti, (di + 1) % self.d_model);
            rms_norm(0.55 * local + 0.35 * m + 0.10 * neighbor)
        })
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
pub struct RecurrentStateUpdate;

impl RecurrentStateUpdate {
    pub fn forward(&self, h_prev: &Tensor2, block_summary: &Tensor2) -> Tensor2 {
        assert_eq!(h_prev.b, block_summary.b);
        assert_eq!(h_prev.d, block_summary.d);
        let mut out = Tensor2::zeros(h_prev.b, h_prev.d);
        for bi in 0..h_prev.b {
            for di in 0..h_prev.d {
                let hp = h_prev.get(bi, di);
                let s = block_summary.get(bi, di);
                let candidate = (0.5 * hp + 0.5 * s).tanh();
                let gate = sigmoid(0.25 * hp + 0.75 * s);
                out.set(bi, di, (1.0 - gate) * hp + gate * candidate);
            }
        }
        out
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
    pub fast_memory: FastAssociativeMemory,
    pub fpm: SlowFpmMemory,
    pub fusion: MemoryFusion,
    pub deq: BlockDeq,
    pub state_update: RecurrentStateUpdate,
    pub decoder: Decoder,
}

impl BlockDeqModel {
    pub fn new(config: &ArchitectureConfig, fast_entries: usize, fpm_prototypes: usize) -> Self {
        Self {
            embed: TokenEmbedding::new(config.vocab_size, config.d_r),
            fast_memory: FastAssociativeMemory::new(fast_entries, config.d_r),
            fpm: SlowFpmMemory::new(fpm_prototypes, config.d_r),
            fusion: MemoryFusion::new(),
            deq: BlockDeq::new(config.d_r, config.max_deq_iters, config.deq_epsilon),
            state_update: RecurrentStateUpdate,
            decoder: Decoder::new(config.vocab_size, config.d_r),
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
        assert_eq!(h_prev.b, batch);
        let x = self.embed.forward(tokens, batch, block_len);
        let q = make_memory_query(&x, h_prev);
        let r_fast = if use_memory {
            self.fast_memory.retrieve(&q)
        } else {
            Tensor3::zeros(batch, block_len, x.d)
        };
        let r_fpm = if use_memory {
            self.fpm.retrieve(&q)
        } else {
            Tensor3::zeros(batch, block_len, x.d)
        };
        let memory = self.fusion.forward(&x, h_prev, &r_fast, &r_fpm);
        let deq_out = self.deq.solve(&x, h_prev, &memory);
        let logits = self.decoder.forward(&deq_out.z_star);
        let summary = deq_out.z_star.last_position();
        let h_curr = self.state_update.forward(h_prev, &summary);
        if write_memory {
            self.fast_memory
                .write_from_block(&x, h_prev, &deq_out.z_star, &h_curr);
        }
        ModelBlockOutput {
            logits,
            h_curr,
            x,
            memory,
            z_star: deq_out.z_star,
            deq_iterations: deq_out.iterations,
            deq_residual: deq_out.residual,
            fast_gate_mean: self.fusion.last_fast_gate_mean,
            fpm_gate_mean: self.fusion.last_fpm_gate_mean,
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
}

fn make_memory_query(x: &Tensor3, h_prev: &Tensor2) -> Tensor3 {
    Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
        0.5 * x.get(bi, ti, di) + 0.5 * h_prev.get(bi, di)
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
) -> Tensor3 {
    if keys.is_empty() {
        return Tensor3::zeros(query.b, query.k, query.d);
    }
    Tensor3::from_fn(query.b, query.k, query.d, |bi, ti, di| {
        let mut q = vec![0.0; d_model];
        for (d, qd) in q.iter_mut().enumerate().take(d_model) {
            *qd = query.get(bi, ti, d);
        }
        let idx = best_cosine(&q, keys).map(|(idx, _)| idx).unwrap_or(0);
        values[idx][di]
    })
}

fn best_cosine(query: &[f32], keys: &[Vec<f32>]) -> Option<(usize, f32)> {
    keys.iter()
        .enumerate()
        .map(|(idx, key)| (idx, cosine(query, key)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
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
    fn memory_gate_feedback_closes_on_negative_utility() {
        let mut fusion = MemoryFusion::new();
        let before = fusion.biases();
        fusion.apply_utility_feedback(-0.5, 0.2);
        let after = fusion.biases();

        assert!(after.0 < before.0);
        assert!(after.1 < before.1);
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
        let update = RecurrentStateUpdate;
        let h_prev = Tensor2::zeros(1, 2);
        let z = Tensor3::from_fn(1, 4, 2, |_, k, d| (10 * k + d) as f32 * 0.01);
        let summary = z.last_position();
        let h_curr = update.forward(&h_prev, &summary);

        assert_eq!(summary.get(0, 0), z.get(0, 3, 0));
        assert_ne!(h_curr.get(0, 0), 0.0);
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
