use aideen_backbone::block_deq_model::{BlockDeqModel, Tensor2};
use aideen_core::state::ArchitectureConfig;

fn main() {
    let batch = env_usize("AIDEEN_BLOCK_DEQ_BATCH", 2);
    let block_len = env_usize("AIDEEN_BLOCK_DEQ_K", 8);
    let steps = env_usize("AIDEEN_BLOCK_DEQ_STEPS", 4);
    let use_memory = env_bool("AIDEEN_BLOCK_DEQ_MEMORY", false);
    let train_decoder = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_DECODER", true);
    let train_embedding = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_EMBED", true);
    let decoder_lr = env_f32("AIDEEN_BLOCK_DEQ_DECODER_LR", 0.25);
    let embed_lr = env_f32("AIDEEN_BLOCK_DEQ_EMBED_LR", 0.05);
    let gate_lr = env_f32("AIDEEN_BLOCK_DEQ_GATE_LR", 0.2);
    let memory_warmup_writes = env_usize("AIDEEN_BLOCK_DEQ_MEMORY_WARMUP_WRITES", 1);
    let memory_write_min_utility = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_WRITE_MIN_UTILITY", 0.0);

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
        "block_deq_probe batch={} block_len={} d={} vocab={} steps={} memory={} train_decoder={} train_embedding={} decoder_lr={} embed_lr={} gate_lr={} mem_warmup={} mem_write_min_utility={}",
        batch,
        block_len,
        config.d_r,
        config.vocab_size,
        steps,
        use_memory,
        train_decoder,
        train_embedding,
        decoder_lr,
        embed_lr,
        gate_lr,
        memory_warmup_writes,
        memory_write_min_utility
    );

    for step in 0..steps {
        let tokens = make_tokens(batch, block_len, step, config.vocab_size);
        let targets = make_next_token_targets(&tokens, config.vocab_size);
        let loss_without_memory = if use_memory {
            let ablated =
                model.forward_block_with_options(&tokens, batch, block_len, &h_curr, false, false);
            Some(block_loss_for_targets(&ablated.logits, &targets))
        } else {
            None
        };
        let out =
            model.forward_block_with_options(&tokens, batch, block_len, &h_curr, use_memory, false);
        let loss = block_loss_for_targets(&out.logits, &targets);
        let memory_utility = loss_without_memory.map(|ablated| ablated - loss);
        let write_memory = use_memory
            && (step < memory_warmup_writes
                || memory_utility.unwrap_or(f32::NEG_INFINITY) >= memory_write_min_utility);
        if write_memory {
            model
                .fast_memory
                .write_from_block(&out.x, &h_curr, &out.z_star, &out.h_curr);
        }
        if use_memory {
            model.train_memory_gates_from_utility(memory_utility.unwrap_or(0.0), gate_lr);
        }
        let train_out = if train_decoder {
            Some(model.train_decoder_on_block(&out.z_star, &targets, decoder_lr))
        } else {
            None
        };
        let embed_grad_rms = if train_embedding {
            train_out.as_ref().map(|train_out| {
                model.train_embedding_straight_through(&tokens, &train_out.grad_z, embed_lr)
            })
        } else {
            None
        };
        total_loss += loss * (batch * block_len) as f32;
        total_tokens += batch * block_len;
        h_curr = out.h_curr;
        if write_memory && step % 2 == 1 {
            model.fpm.consolidate_from_fast(&model.fast_memory);
        }
        let delta_h = h_rms(&h_curr);
        let (fast_bias, fpm_bias) = model.fusion.biases();
        if let Some(train_out) = train_out {
            let post_logits = model.decoder.forward(&out.z_star);
            let post_loss = block_loss_for_targets(&post_logits, &targets);
            println!(
                "step={} loss_pre={:.4} loss_train={:.4} loss_post={:.4} mem_utility={:.4} mem_write={} fast_entries={} fpm_proto={} gate_bias=({:.3e},{:.3e}) deq_iter={} residual={:.3e} fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e} grad_z={:.3e} embed_grad={:.3e}",
                step,
                loss,
                train_out.loss,
                post_loss,
                memory_utility.unwrap_or(0.0),
                write_memory,
                model.fast_memory.len(),
                model.fpm.len(),
                fast_bias,
                fpm_bias,
                out.deq_iterations,
                out.deq_residual,
                out.fast_gate_mean,
                out.fpm_gate_mean,
                delta_h,
                tensor_rms(&train_out.grad_z),
                embed_grad_rms.unwrap_or(0.0)
            );
        } else {
            println!(
                "step={} loss={:.4} mem_utility={:.4} mem_write={} fast_entries={} fpm_proto={} gate_bias=({:.3e},{:.3e}) deq_iter={} residual={:.3e} fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e}",
                step,
                loss,
                memory_utility.unwrap_or(0.0),
                write_memory,
                model.fast_memory.len(),
                model.fpm.len(),
                fast_bias,
                fpm_bias,
                out.deq_iterations,
                out.deq_residual,
                out.fast_gate_mean,
                out.fpm_gate_mean,
                delta_h
            );
        }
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

fn make_next_token_targets(tokens: &[u32], vocab: usize) -> Vec<u32> {
    tokens
        .iter()
        .map(|tok| ((*tok as usize + 1) % vocab.max(1)) as u32)
        .collect()
}

fn block_loss_for_targets(
    logits: &aideen_backbone::block_deq_model::Tensor3,
    targets: &[u32],
) -> f32 {
    assert_eq!(targets.len(), logits.b * logits.k);
    let mut loss = 0.0;
    let mut n = 0usize;
    for b in 0..logits.b {
        for k in 0..logits.k {
            let target = targets[b * logits.k + k];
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

fn tensor_rms(t: &aideen_backbone::block_deq_model::Tensor3) -> f32 {
    let ss = t.data.iter().map(|x| x * x).sum::<f32>();
    (ss / t.data.len().max(1) as f32).sqrt()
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
