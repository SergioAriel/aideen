use aideen_backbone::block_deq_model::{BlockDeqModel, Tensor2};
use aideen_core::state::ArchitectureConfig;

fn main() {
    let batch = env_usize("AIDEEN_BLOCK_DEQ_BATCH", 2);
    let block_len = env_usize("AIDEEN_BLOCK_DEQ_K", 8);
    let steps = env_usize("AIDEEN_BLOCK_DEQ_STEPS", 4);
    let use_memory = env_bool("AIDEEN_BLOCK_DEQ_MEMORY", false);

    let mut config = ArchitectureConfig {
        d_r: env_usize("AIDEEN_BLOCK_DEQ_D", 32),
        vocab_size: env_usize("AIDEEN_BLOCK_DEQ_VOCAB", 64),
        ctx_len: block_len,
        max_deq_iters: env_usize("AIDEEN_BLOCK_DEQ_ITERS", 8),
        deq_epsilon: env_f32("AIDEEN_BLOCK_DEQ_EPS", 1.0e-4),
        ..ArchitectureConfig::default()
    };
    config.h_slots = 1;

    let mut model = BlockDeqModel::new(&config, 512, 32);
    let mut h_curr = Tensor2::zeros(batch, config.d_r);
    let mut total_loss = 0.0f32;
    let mut total_tokens = 0usize;

    println!(
        "block_deq_probe batch={} block_len={} d={} vocab={} steps={} memory={}",
        batch, block_len, config.d_r, config.vocab_size, steps, use_memory
    );

    for step in 0..steps {
        let tokens = make_tokens(batch, block_len, step, config.vocab_size);
        let out = model.forward_block(&tokens, batch, block_len, &h_curr, use_memory);
        let loss = block_next_token_loss(&out.logits, &tokens, config.vocab_size);
        total_loss += loss * (batch * block_len) as f32;
        total_tokens += batch * block_len;
        h_curr = out.h_curr;
        if use_memory && step % 2 == 1 {
            model.fpm.consolidate_from_fast(&model.fast_memory);
        }
        let delta_h = h_rms(&h_curr);
        println!(
            "step={} loss={:.4} deq_iter={} residual={:.3e} fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e}",
            step,
            loss,
            out.deq_iterations,
            out.deq_residual,
            out.fast_gate_mean,
            out.fpm_gate_mean,
            delta_h
        );
    }

    println!(
        "summary avg_loss={:.4} ppl_proxy={:.4}",
        total_loss / total_tokens.max(1) as f32,
        (total_loss / total_tokens.max(1) as f32).exp()
    );
}

fn make_tokens(batch: usize, block_len: usize, step: usize, vocab: usize) -> Vec<u32> {
    let mut out = vec![0u32; batch * block_len];
    for b in 0..batch {
        for k in 0..block_len {
            out[b * block_len + k] = ((step * block_len + k + b * 7) % vocab.max(1)) as u32;
        }
    }
    out
}

fn block_next_token_loss(
    logits: &aideen_backbone::block_deq_model::Tensor3,
    tokens: &[u32],
    vocab: usize,
) -> f32 {
    let mut loss = 0.0;
    let mut n = 0usize;
    for b in 0..logits.b {
        for k in 0..logits.k {
            let target = ((tokens[b * logits.k + k] as usize + 1) % vocab.max(1)) as u32;
            loss += cross_entropy_at(logits, b, k, target as usize);
            n += 1;
        }
    }
    loss / n.max(1) as f32
}

fn cross_entropy_at(
    logits: &aideen_backbone::block_deq_model::Tensor3,
    b: usize,
    k: usize,
    target: usize,
) -> f32 {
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

fn h_rms(h: &Tensor2) -> f32 {
    let ss = h.data.iter().map(|x| x * x).sum::<f32>();
    (ss / h.data.len().max(1) as f32).sqrt()
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(default)
}

fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(default)
}
