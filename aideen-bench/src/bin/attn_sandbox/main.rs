use aideen_backbone::lm_head::LmHead;
use aideen_backbone::mamba_slot_reasoning::MambaSlotReasoning;
use aideen_backbone::tokenizer::Tokenizer;
use aideen_core::state::{ArchitectureConfig, HSlots};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::env;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
enum InnerMode {
    Slot,
    IterDense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryMode {
    None,
    KvQuant,
}

#[derive(Debug, Clone, Copy)]
struct Case {
    name: &'static str,
    inner: InnerMode,
    memory: MemoryMode,
}

struct SandboxModel {
    config: ArchitectureConfig,
    reasoning: MambaSlotReasoning,
    lm_head: LmHead,
    tokenizer: Tokenizer,
}

#[derive(Debug, Clone)]
struct KvEntry {
    k: DVector<f32>,
    v: DVector<f32>,
}

#[derive(Debug, Clone)]
struct QuantKvEntry {
    k_scale: f32,
    k_res_scale: f32,
    v_scale: f32,
    v_res_scale: f32,
    k_q: Vec<i8>,
    k_res_q: Vec<i8>,
    v_q: Vec<i8>,
    v_res_q: Vec<i8>,
}

#[derive(Debug, Clone, Copy)]
struct TokenMetrics {
    iters: usize,
    max_delta: f32,
    contractivity: f32,
    conv_ok: bool,
    loss: f32,
}

#[derive(Debug)]
struct RunSummary {
    name: &'static str,
    mean_loss: f32,
    mean_iters: f32,
    mean_delta: f32,
    mean_contr: f32,
    conv_ratio: f32,
    elapsed_s: f32,
    tps: f32,
    mem_bytes_per_token: usize,
    recall_top1: Option<f32>,
    recall_cos: Option<f32>,
}

fn env_usize(key: &str, default: usize) -> usize {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default)
}

fn env_case_filter() -> Option<String> {
    env::var("AIDEEN_SANDBOX_CASE_FILTER")
        .ok()
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

fn make_config() -> ArchitectureConfig {
    let mut cfg = ArchitectureConfig::default();
    cfg.vocab_size = env_usize("AIDEEN_SANDBOX_VOCAB", 96);
    cfg.ctx_len = env_usize("AIDEEN_SANDBOX_CTX", 32);
    cfg.d_r = env_usize("AIDEEN_SANDBOX_D", 96);
    cfg.h_slots = env_usize("AIDEEN_SANDBOX_SLOTS", 8);
    cfg.max_deq_iters = env_usize("AIDEEN_SANDBOX_MAX_ITERS", 12);
    cfg.deq_epsilon = 1e-4;
    cfg.train_deq = false;
    cfg
}

fn make_model(seed: u64, cfg: &ArchitectureConfig) -> SandboxModel {
    let mut tok = Tokenizer::new_empty(cfg.vocab_size, cfg.clone());
    tok.vocab = (0..cfg.vocab_size)
        .map(|i| (32u8 + (i as u8 % 90)) as char)
        .collect();

    let mut rng = StdRng::seed_from_u64(seed);
    tok.embeddings = DMatrix::from_fn(cfg.vocab_size, cfg.d_r, |_, _| {
        (rng.gen::<f32>() - 0.5) * 0.02
    });

    SandboxModel {
        config: cfg.clone(),
        reasoning: MambaSlotReasoning::new_with_seed(cfg.clone(), seed),
        lm_head: LmHead::new(cfg.clone()),
        tokenizer: tok,
    }
}

fn synth_tokens(n: usize, vocab: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 11 + i / 3 + 17) % vocab) as u32)
        .collect()
}

fn cross_entropy(logits: &DVector<f32>, target: u32) -> f32 {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|x| (*x - max_l).exp()).sum::<f32>().max(1e-12);
    let log_denom = max_l + sum_exp.ln();
    let tgt = target as usize;
    let tgt_logit = logits.get(tgt).copied().unwrap_or(0.0);
    -(tgt_logit - log_denom)
}

fn rms_norm(x: &DVector<f32>, scale: &DVector<f32>) -> DVector<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let rms = (mean_sq + 1e-6).sqrt();
    x.map(|v| v / rms).component_mul(scale)
}

fn pooled(h: &HSlots, cfg: &ArchitectureConfig) -> DVector<f32> {
    let mut acc = DVector::zeros(cfg.d_r);
    for k in 0..cfg.h_slots {
        acc += h.slot(k);
    }
    acc / cfg.h_slots as f32
}

fn slot_attn(model: &SandboxModel, h: &HSlots) -> HSlots {
    let d_r = model.config.d_r;
    let h_slots = model.config.h_slots;
    let scale = (d_r as f32).sqrt().recip();

    let qs: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_q * h.slot(k))
        .collect();
    let ks: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_k * h.slot(k))
        .collect();
    let vs: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_v * h.slot(k))
        .collect();

    let mut next = HSlots::zeros(&model.config);
    for q_idx in 0..h_slots {
        let raw_scores: Vec<f32> = ks.iter().map(|k| qs[q_idx].dot(k) * scale).collect();
        let max_s = raw_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = raw_scores.iter().map(|s| (s - max_s).exp()).collect();
        let sum_exp: f32 = exps.iter().sum::<f32>().max(1e-12);
        let attn_w: Vec<f32> = exps.iter().map(|e| e / sum_exp).collect();

        let mixed = attn_w
            .iter()
            .zip(vs.iter())
            .map(|(a, v)| v * *a)
            .fold(DVector::zeros(d_r), |acc, v| acc + v);
        next.set_slot(q_idx, &(&model.reasoning.w_o * mixed));
    }
    next
}

fn iter_dense_attn(model: &SandboxModel, h: &HSlots) -> HSlots {
    let d_r = model.config.d_r;
    let h_slots = model.config.h_slots;
    let scale = (d_r as f32).sqrt().recip();

    let qs: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_q * h.slot(k))
        .collect();
    let ks: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_k * h.slot(k))
        .collect();
    let vs: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_v * h.slot(k))
        .collect();
    let pooled_q = qs
        .iter()
        .fold(DVector::zeros(d_r), |acc, q| acc + q)
        / h_slots as f32;

    let raw_scores: Vec<f32> = ks.iter().map(|k| pooled_q.dot(k) * scale).collect();
    let max_s = raw_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = raw_scores.iter().map(|s| (s - max_s).exp()).collect();
    let sum_exp: f32 = exps.iter().sum::<f32>().max(1e-12);
    let attn_w: Vec<f32> = exps.iter().map(|e| e / sum_exp).collect();
    let mixed = attn_w
        .iter()
        .zip(vs.iter())
        .map(|(a, v)| v * *a)
        .fold(DVector::zeros(d_r), |acc, v| acc + v);
    let out = &model.reasoning.w_o * mixed;

    let mut next = HSlots::zeros(&model.config);
    for q_idx in 0..h_slots {
        next.set_slot(q_idx, &out);
    }
    next
}

fn quantize_vec(v: &DVector<f32>) -> (f32, Vec<i8>) {
    let max_abs = v.iter().fold(0.0f32, |acc, x| acc.max(x.abs())).max(1e-8);
    let scale = max_abs / 127.0;
    let q = v
        .iter()
        .map(|x| (x / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (scale, q)
}

fn dequantize_vec(scale: f32, q: &[i8]) -> DVector<f32> {
    DVector::from_iterator(q.len(), q.iter().map(|x| *x as f32 * scale))
}

fn quantize_vec_with_residual(v: &DVector<f32>) -> (f32, Vec<i8>, f32, Vec<i8>) {
    let (base_scale, base_q) = quantize_vec(v);
    let base = dequantize_vec(base_scale, &base_q);
    let residual = v - base;
    let (res_scale, res_q) = quantize_vec(&residual);
    (base_scale, base_q, res_scale, res_q)
}

fn dequantize_vec_with_residual(
    scale: f32,
    q: &[i8],
    res_scale: f32,
    res_q: &[i8],
) -> DVector<f32> {
    dequantize_vec(scale, q) + dequantize_vec(res_scale, res_q)
}

fn memory_bytes_per_token(cfg: &ArchitectureConfig, mode: MemoryMode) -> usize {
    match mode {
        MemoryMode::None => 0,
        MemoryMode::KvQuant => {
            4 * cfg.d_r * std::mem::size_of::<i8>() + 4 * std::mem::size_of::<f32>()
        }
    }
}

fn lookup_memory_quant(
    model: &SandboxModel,
    q_embed: &DVector<f32>,
    cache: &[QuantKvEntry],
) -> DVector<f32> {
    if cache.is_empty() {
        return DVector::zeros(model.config.d_r);
    }
    let q = &model.reasoning.w_q * q_embed;
    let scale = (model.config.d_r as f32).sqrt().recip();
    let decoded_keys: Vec<DVector<f32>> = cache
        .iter()
        .map(|e| dequantize_vec_with_residual(e.k_scale, &e.k_q, e.k_res_scale, &e.k_res_q))
        .collect();
    let scores: Vec<f32> = decoded_keys.iter().map(|k| q.dot(k) * scale).collect();
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
    let sum_exp = exps.iter().sum::<f32>().max(1e-12);
    exps.iter()
        .zip(cache.iter())
        .map(|(e, kv)| {
            dequantize_vec_with_residual(kv.v_scale, &kv.v_q, kv.v_res_scale, &kv.v_res_q)
                * (*e / sum_exp)
        })
        .fold(DVector::zeros(model.config.d_r), |acc, v| acc + v)
}

fn build_slot_aware_kv(model: &SandboxModel, h_star: &HSlots) -> KvEntry {
    let d_r = model.config.d_r;
    let h_slots = model.config.h_slots;
    let scale = (d_r as f32).sqrt().recip();

    let qs: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_q * h_star.slot(k))
        .collect();
    let ks: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_k * h_star.slot(k))
        .collect();
    let vs: Vec<DVector<f32>> = (0..h_slots)
        .map(|k| &model.reasoning.w_v * h_star.slot(k))
        .collect();

    let pooled_q = qs
        .iter()
        .fold(DVector::zeros(d_r), |acc, q| acc + q)
        / h_slots as f32;

    let raw_scores: Vec<f32> = ks.iter().map(|k| pooled_q.dot(k) * scale).collect();
    let max_s = raw_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = raw_scores.iter().map(|s| (s - max_s).exp()).collect();
    let sum_exp = exps.iter().sum::<f32>().max(1e-12);
    let attn_w: Vec<f32> = exps.iter().map(|e| e / sum_exp).collect();

    let k = attn_w
        .iter()
        .zip(ks.iter())
        .map(|(a, k)| k * *a)
        .fold(DVector::zeros(d_r), |acc, v| acc + v);
    let v = attn_w
        .iter()
        .zip(vs.iter())
        .map(|(a, v)| v * *a)
        .fold(DVector::zeros(d_r), |acc, v| acc + v);

    KvEntry { k, v }
}

fn cosine(a: &DVector<f32>, b: &DVector<f32>) -> f32 {
    let na = a.norm();
    let nb = b.norm();
    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        a.dot(b) / (na * nb)
    }
}

fn recall_probe_quant(model: &SandboxModel, cache: &[QuantKvEntry]) -> Option<(f32, f32)> {
    let last = cache.last()?;
    let q = dequantize_vec_with_residual(last.k_scale, &last.k_q, last.k_res_scale, &last.k_res_q);
    let target_v =
        dequantize_vec_with_residual(last.v_scale, &last.v_q, last.v_res_scale, &last.v_res_q);
    let scale = (model.config.d_r as f32).sqrt().recip();
    let decoded_keys: Vec<DVector<f32>> = cache
        .iter()
        .map(|e| dequantize_vec_with_residual(e.k_scale, &e.k_q, e.k_res_scale, &e.k_res_q))
        .collect();
    let scores: Vec<f32> = decoded_keys.iter().map(|k| q.dot(k) * scale).collect();
    let (best_idx, _) = scores
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))?;
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
    let sum_exp = exps.iter().sum::<f32>().max(1e-12);
    let retrieved = exps
        .iter()
        .zip(cache.iter())
        .map(|(e, kv)| {
            dequantize_vec_with_residual(kv.v_scale, &kv.v_q, kv.v_res_scale, &kv.v_res_q)
                * (*e / sum_exp)
        })
        .fold(DVector::zeros(model.config.d_r), |acc, v| acc + v);
    let top1 = if best_idx + 1 == cache.len() { 1.0 } else { 0.0 };
    Some((top1, cosine(&retrieved, &target_v)))
}

fn deq_step(
    model: &SandboxModel,
    h: &HSlots,
    query: &DVector<f32>,
    inner: InnerMode,
    memory_ctx: Option<&DVector<f32>>,
) -> HSlots {
    let h_slots = model.config.h_slots;
    let input_signal = &model.reasoning.w_in * query;
    let inner_out = match inner {
        InnerMode::Slot => slot_attn(model, h),
        InnerMode::IterDense => iter_dense_attn(model, h),
    };

    let mut out = HSlots::zeros(&model.config);
    for k in 0..h_slots {
        let h_prev = h.slot(k);
        let attn = inner_out.slot(k);
        let mut combined =
            attn + &input_signal + (&h_prev * model.reasoning.residual_alpha);
        if let Some(mem) = memory_ctx {
            combined += mem;
        }
        let f_h = rms_norm(&combined, &model.reasoning.norm_scale);
        let beta = model.reasoning.damping;
        let h_new = f_h * beta + h_prev * (1.0 - beta);
        out.set_slot(k, &h_new);
    }
    out
}

fn run_picard(
    model: &SandboxModel,
    h0: &HSlots,
    q: &DVector<f32>,
    inner: InnerMode,
    memory_ctx: Option<&DVector<f32>>,
) -> (HSlots, usize, f32, f32) {
    let mut h = h0.clone();
    let mut prev_delta = 0.0f32;
    let mut contr = 0.0f32;
    let mut final_delta = 0.0f32;
    let mut used = model.config.max_deq_iters;
    for i in 0..model.config.max_deq_iters {
        let h_next = deq_step(model, &h, q, inner, memory_ctx);
        let mut dmax = 0.0f32;
        for (a, b) in h_next.to_flat().iter().zip(h.to_flat().iter()) {
            dmax = dmax.max((a - b).abs());
        }
        if i > 0 && prev_delta > 1e-12 {
            contr = dmax / prev_delta;
        }
        prev_delta = dmax;
        final_delta = dmax;
        h = h_next;
        if dmax < model.config.deq_epsilon {
            used = i + 1;
            break;
        }
    }
    (h, used, final_delta, contr)
}

fn summarize(
    name: &'static str,
    rows: &[TokenMetrics],
    elapsed_s: f32,
    tokens_processed: usize,
    mem_bytes_per_token: usize,
    recall_top1: Option<f32>,
    recall_cos: Option<f32>,
) -> RunSummary {
    let n = rows.len().max(1) as f32;
    RunSummary {
        name,
        mean_loss: rows.iter().map(|r| r.loss).sum::<f32>() / n,
        mean_iters: rows.iter().map(|r| r.iters as f32).sum::<f32>() / n,
        mean_delta: rows.iter().map(|r| r.max_delta).sum::<f32>() / n,
        mean_contr: rows.iter().map(|r| r.contractivity).sum::<f32>() / n,
        conv_ratio: rows.iter().filter(|r| r.conv_ok).count() as f32 / n,
        elapsed_s,
        tps: tokens_processed as f32 / elapsed_s.max(1e-9),
        mem_bytes_per_token,
        recall_top1,
        recall_cos,
    }
}

fn print_summary(s: &RunSummary) {
    let recall_top1 = s
        .recall_top1
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "n/a".to_string());
    let recall_cos = s
        .recall_cos
        .map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "n/a".to_string());
    println!(
        "{:<24} loss={:.4} iters={:.2} maxΔ={:.3e} contr={:.3} conv_ok={:.1}% elapsed={:.3}s tps={:.2} mem/token={}B recall_top1={} recall_cos={}",
        s.name,
        s.mean_loss,
        s.mean_iters,
        s.mean_delta,
        s.mean_contr,
        s.conv_ratio * 100.0,
        s.elapsed_s,
        s.tps,
        s.mem_bytes_per_token,
        recall_top1,
        recall_cos,
    );
}

fn run_case(model: &SandboxModel, case: Case, tokens: &[u32]) -> RunSummary {
    let mut h_state = HSlots::zeros(&model.config);
    let mut kv_quant = Vec::<QuantKvEntry>::new();
    let mut rows = Vec::<TokenMetrics>::new();
    let mut recall_top1_sum = 0.0f32;
    let mut recall_cos_sum = 0.0f32;
    let mut recall_count = 0usize;
    let start = Instant::now();

    for t in model.config.ctx_len..(tokens.len() - 1) {
        let ctx = &tokens[t - model.config.ctx_len..t];
        let target = tokens[t + 1];
        let q = model.tokenizer.embed_context(ctx, model.config.ctx_len);

        let mem_ctx = match case.memory {
            MemoryMode::None => None,
            MemoryMode::KvQuant => Some(lookup_memory_quant(model, &q, &kv_quant)),
        };
        let mem_ctx_ref = mem_ctx.as_ref();

        let (h_star, iters, max_delta, contr) =
            run_picard(model, &h_state, &q, case.inner, mem_ctx_ref);
        let h_pool = pooled(&h_star, &model.config);
        let logits = model.lm_head.forward_on_flat(h_pool.as_slice());
        let loss = cross_entropy(&logits, target);
        rows.push(TokenMetrics {
            iters,
            max_delta,
            contractivity: contr,
            conv_ok: max_delta < model.config.deq_epsilon,
            loss,
        });

        match case.memory {
            MemoryMode::None => {}
            MemoryMode::KvQuant => {
                let kv = build_slot_aware_kv(model, &h_star);
                let (k_scale, k_q, k_res_scale, k_res_q) =
                    quantize_vec_with_residual(&kv.k);
                let (v_scale, v_q, v_res_scale, v_res_q) =
                    quantize_vec_with_residual(&kv.v);
                kv_quant.push(QuantKvEntry {
                    k_scale,
                    k_res_scale,
                    v_scale,
                    v_res_scale,
                    k_q,
                    k_res_q,
                    v_q,
                    v_res_q,
                });
            }
        }

        match case.memory {
            MemoryMode::None => {}
            MemoryMode::KvQuant => {
                if let Some((top1, cos)) = recall_probe_quant(model, &kv_quant) {
                    recall_top1_sum += top1;
                    recall_cos_sum += cos;
                    recall_count += 1;
                }
            }
        }

        h_state = h_star;
    }

    let (recall_top1, recall_cos) = if recall_count > 0 {
        (
            Some(recall_top1_sum / recall_count as f32),
            Some(recall_cos_sum / recall_count as f32),
        )
    } else {
        (None, None)
    };

    summarize(
        case.name,
        &rows,
        start.elapsed().as_secs_f32(),
        rows.len(),
        memory_bytes_per_token(&model.config, case.memory),
        recall_top1,
        recall_cos,
    )
}

fn main() {
    let cfg = make_config();
    let seed = env_u64("AIDEEN_SANDBOX_SEED", 2026);
    let token_count = env_usize("AIDEEN_SANDBOX_TOKENS", 512);
    let filter = env_case_filter();
    let model = make_model(seed, &cfg);
    let tokens = synth_tokens(token_count, cfg.vocab_size);

    let cases = [
        Case {
            name: "slot",
            inner: InnerMode::Slot,
            memory: MemoryMode::None,
        },
        Case {
            name: "slot-kv-quant",
            inner: InnerMode::Slot,
            memory: MemoryMode::KvQuant,
        },
        Case {
            name: "iter-dense",
            inner: InnerMode::IterDense,
            memory: MemoryMode::None,
        },
        Case {
            name: "iter-dense-kv-quant",
            inner: InnerMode::IterDense,
            memory: MemoryMode::KvQuant,
        },
    ];

    println!("AIDEEN Attention Sandbox (isolated CPU toy lab)");
    println!(
        "config: d_r={} h_slots={} ctx={} max_iters={} eps={} tokens={}",
        cfg.d_r, cfg.h_slots, cfg.ctx_len, cfg.max_deq_iters, cfg.deq_epsilon, token_count
    );
    println!(
        "scope: compare internal operator and explicit memory in isolation; quant mode uses base+residual int8 quantization as a closer TurboQuant-style proxy, not a final faithful implementation."
    );
    println!("{}", "-".repeat(120));

    for case in cases {
        if let Some(f) = filter.as_ref() {
            if case.name.to_ascii_lowercase() != *f {
                continue;
            }
        }
        let summary = run_case(&model, case, &tokens);
        print_summary(&summary);
    }
}
