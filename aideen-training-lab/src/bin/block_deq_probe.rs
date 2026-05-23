use aideen_backbone::block_deq_model::{
    BlockDeqModel, BlockTrainConfig, DeqFieldMode, DeqMixerMode, FastValueMode, FpmMode, Tensor2,
};
use aideen_core::state::ArchitectureConfig;

fn main() {
    let batch = env_usize("AIDEEN_BLOCK_DEQ_BATCH", 2);
    let block_len = env_usize("AIDEEN_BLOCK_DEQ_K", 8);
    let steps = env_usize("AIDEEN_BLOCK_DEQ_STEPS", 4);
    let field_mode = std::env::var("AIDEEN_BLOCK_DEQ_MODE")
        .ok()
        .map(|v| DeqFieldMode::parse(&v))
        .unwrap_or(DeqFieldMode::Block);
    let use_memory = env_bool("AIDEEN_BLOCK_DEQ_MEMORY", false);
    let use_fpm_memory = env_bool("AIDEEN_BLOCK_DEQ_FPM", false);
    let slot_count = env_usize("AIDEEN_BLOCK_DEQ_SLOTS", 1);
    let projection_rank = env_usize("AIDEEN_BLOCK_DEQ_PROJ_RANK", 32);
    let mixer_mode = std::env::var("AIDEEN_BLOCK_DEQ_MIXER")
        .ok()
        .map(|v| DeqMixerMode::parse(&v))
        .unwrap_or(DeqMixerMode::DepthwiseConv);
    let fpm_mode = std::env::var("AIDEEN_BLOCK_DEQ_FPM_MODE")
        .ok()
        .map(|v| FpmMode::parse(&v))
        .unwrap_or(FpmMode::OperatorLowRank);
    let train_decoder = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_DECODER", true);
    let train_embedding = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_EMBED", true);
    let train_deq_transition = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_DEQ", true);
    let train_state_update = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_STATE", true);
    let train_memory_projection = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_MEMORY_PROJ", true);
    let train_slot_router = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_ROUTER", true);
    let train_cross_read = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_CROSS_READ", true);
    let train_fpm_operator = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_FPM_OPERATOR", true);
    let decoder_lr = env_f32("AIDEEN_BLOCK_DEQ_DECODER_LR", 0.25);
    let embed_lr = env_f32("AIDEEN_BLOCK_DEQ_EMBED_LR", 0.05);
    let deq_lr = env_f32("AIDEEN_BLOCK_DEQ_DEQ_LR", 0.01);
    let state_lr = env_f32("AIDEEN_BLOCK_DEQ_STATE_LR", 0.05);
    let memory_projection_lr = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_PROJ_LR", 0.01);
    let router_lr = env_f32("AIDEEN_BLOCK_DEQ_ROUTER_LR", 0.01);
    let cross_read_lr = env_f32("AIDEEN_BLOCK_DEQ_CROSS_READ_LR", 0.01);
    let fpm_operator_lr = env_f32("AIDEEN_BLOCK_DEQ_FPM_OPERATOR_LR", 0.01);
    let gate_lr = env_f32("AIDEEN_BLOCK_DEQ_GATE_LR", 0.2);
    let memory_warmup_writes = env_usize("AIDEEN_BLOCK_DEQ_MEMORY_WARMUP_WRITES", 1);
    let memory_write_min_utility = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_WRITE_MIN_UTILITY", 0.0);
    let memory_retrieval_top_k = env_usize("AIDEEN_BLOCK_DEQ_MEMORY_TOP_K", 1);
    let memory_retrieval_min_cosine = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_MIN_COSINE", 0.0);
    let memory_loss_weight_projection = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_LOSS_PROJ", 1.0);
    let memory_loss_weight_retrieval = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_LOSS_RETR", 1.0);
    let memory_loss_weight_fused = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_LOSS_FUSED", 1.0);
    let fpm_min_usage = env_f32("AIDEEN_BLOCK_DEQ_FPM_MIN_USAGE", 1.0);
    let fpm_min_utility = env_f32("AIDEEN_BLOCK_DEQ_FPM_MIN_UTILITY", 1.0e-6);
    let fpm_min_stability = env_f32("AIDEEN_BLOCK_DEQ_FPM_MIN_STABILITY", 0.0);
    let fpm_consolidate_every = env_usize("AIDEEN_BLOCK_DEQ_FPM_CONSOLIDATE_EVERY", 2);
    let consolidate_fpm = env_bool("AIDEEN_BLOCK_DEQ_CONSOLIDATE_FPM", use_fpm_memory);
    let value_mode = std::env::var("AIDEEN_BLOCK_DEQ_VALUE_MODE")
        .ok()
        .map(|v| FastValueMode::parse(&v))
        .unwrap_or(FastValueMode::DeltaH);

    let mut config = ArchitectureConfig {
        d_r: env_usize("AIDEEN_BLOCK_DEQ_D", 32),
        vocab_size: env_usize("AIDEEN_BLOCK_DEQ_VOCAB", 64),
        ctx_len: block_len,
        max_deq_iters: env_usize("AIDEEN_BLOCK_DEQ_ITERS", 8),
        deq_epsilon: env_f32("AIDEEN_BLOCK_DEQ_EPS", 1.0e-4),
        ..ArchitectureConfig::default()
    };
    config.h_slots = 1;
    config.h_slots = slot_count.max(config.h_slots);

    let mut model = BlockDeqModel::new(&config, 512, 32);
    let mut h_curr = Tensor2::zeros(batch, config.d_r);
    let train_config = BlockTrainConfig {
        field_mode,
        slot_count,
        projection_rank,
        mixer_mode,
        fpm_mode,
        use_memory,
        use_fpm_memory,
        train_decoder,
        train_embedding,
        train_deq_transition,
        train_state_update,
        train_memory_projection,
        train_slot_router,
        train_cross_read,
        train_fpm_operator,
        decoder_lr,
        embed_lr,
        deq_lr,
        state_lr,
        memory_projection_lr,
        router_lr,
        cross_read_lr,
        fpm_operator_lr,
        gate_lr,
        memory_warmup_writes,
        memory_write_min_utility,
        memory_retrieval_top_k,
        memory_retrieval_min_cosine,
        memory_loss_weight_projection,
        memory_loss_weight_retrieval,
        memory_loss_weight_fused,
        fpm_min_usage,
        fpm_min_utility,
        fpm_min_stability,
        fpm_consolidate_every,
        value_mode,
        consolidate_fpm,
    };
    let mut total_loss = 0.0f32;
    let mut total_tokens = 0usize;

    println!(
        "block_deq_probe mode={} slots={} proj_rank={} mixer={} fpm_mode={} batch={} block_len={} d={} vocab={} steps={} fast_memory={} fpm_memory={} value_mode={} train_decoder={} train_embedding={} train_deq={} train_state={} train_memory_proj={} train_router={} train_cross_read={} train_fpm_op={} decoder_lr={} embed_lr={} deq_lr={} state_lr={} memory_proj_lr={} router_lr={} cross_read_lr={} fpm_op_lr={} gate_lr={} mem_warmup={} mem_write_min_utility={} mem_top_k={} mem_min_cosine={} mem_loss_w=({},{},{}) fpm_min_usage={} fpm_min_utility={} fpm_min_stability={} fpm_every={} consolidate_fpm={}",
        field_mode.label(),
        config.h_slots,
        projection_rank,
        mixer_mode.label(),
        fpm_mode.label(),
        batch,
        block_len,
        config.d_r,
        config.vocab_size,
        steps,
        use_memory,
        use_fpm_memory,
        value_mode.label(),
        train_decoder,
        train_embedding,
        train_deq_transition,
        train_state_update,
        train_memory_projection,
        train_slot_router,
        train_cross_read,
        train_fpm_operator,
        decoder_lr,
        embed_lr,
        deq_lr,
        state_lr,
        memory_projection_lr,
        router_lr,
        cross_read_lr,
        fpm_operator_lr,
        gate_lr,
        memory_warmup_writes,
        memory_write_min_utility,
        memory_retrieval_top_k,
        memory_retrieval_min_cosine,
        memory_loss_weight_projection,
        memory_loss_weight_retrieval,
        memory_loss_weight_fused,
        fpm_min_usage,
        fpm_min_utility,
        fpm_min_stability,
        fpm_consolidate_every,
        consolidate_fpm
    );

    for step in 0..steps {
        let tokens = make_tokens(batch, block_len, step, config.vocab_size);
        let step_out =
            model.train_block_step(&tokens, batch, block_len, &h_curr, step, &train_config);
        let metrics = step_out.metrics;
        total_loss += metrics.loss_pre * (batch * block_len) as f32;
        total_tokens += batch * block_len;
        h_curr = step_out.h_curr;

        if train_decoder {
            println!(
                "step={} loss_pre={:.4} loss_train={:.4} loss_post={:.4} mem_utility={:.4} mem_write={} fast_entries={} fpm_proto={} fast_usage={:.3e} fast_util={:.3e} key_sim={:.3e} fast_sim={:.3e} fpm_usage={:.3e} fpm_stab={:.3e} fpm_sim={:.3e} trans_cons={:.3e} gate_bias=({:.3e},{:.3e}) deq_iter={}/{} deq_iter_delta={} residual={:.3e} residual_delta={:.3e} deq_loss={:.3e} state_loss={:.3e} mem_proj_loss={:.3e} fast_loss={:.3e} fpm_loss={:.3e} fused_loss={:.3e} proj=({:.3e},{:.3e},{:.3e}) routing=({:.3e},{:.3e},{:.3e}) fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e} grad_z={:.3e} embed_grad={:.3e}",
                step,
                metrics.loss_pre,
                metrics.loss_train,
                metrics.loss_post,
                metrics.memory_utility,
                metrics.memory_written,
                metrics.fast_entries,
                metrics.fpm_prototypes,
                metrics.fast_usage_mean,
                metrics.fast_utility_mean,
                metrics.fast_key_similarity_mean,
                metrics.fast_retrieval_similarity,
                metrics.fpm_usage_mean,
                metrics.fpm_stability_mean,
                metrics.fpm_retrieval_similarity,
                metrics.transition_consistency_loss,
                metrics.fast_gate_bias,
                metrics.fpm_gate_bias,
                metrics.deq_iterations,
                metrics.deq_iterations_without_memory,
                metrics.deq_iteration_delta,
                metrics.deq_residual,
                metrics.deq_residual_delta,
                metrics.deq_residual_loss,
                metrics.state_update_loss,
                metrics.memory_projection_loss,
                metrics.fast_retrieval_loss,
                metrics.fpm_retrieval_loss,
                metrics.fused_memory_loss,
                metrics.projected_query_similarity,
                metrics.projected_key_similarity,
                metrics.projected_value_rms,
                metrics.routing_entropy,
                metrics.slot_collapse_ratio,
                metrics.cross_read_sharpness,
                metrics.fast_gate_mean,
                metrics.fpm_gate_mean,
                metrics.h_rms,
                metrics.grad_z_rms,
                metrics.embed_grad_rms
            );
        } else {
            println!(
                "step={} loss={:.4} mem_utility={:.4} mem_write={} fast_entries={} fpm_proto={} fast_usage={:.3e} fast_util={:.3e} key_sim={:.3e} fast_sim={:.3e} fpm_usage={:.3e} fpm_stab={:.3e} fpm_sim={:.3e} trans_cons={:.3e} gate_bias=({:.3e},{:.3e}) deq_iter={}/{} deq_iter_delta={} residual={:.3e} residual_delta={:.3e} deq_loss={:.3e} state_loss={:.3e} mem_proj_loss={:.3e} fast_loss={:.3e} fpm_loss={:.3e} fused_loss={:.3e} proj=({:.3e},{:.3e},{:.3e}) routing=({:.3e},{:.3e},{:.3e}) fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e}",
                step,
                metrics.loss_pre,
                metrics.memory_utility,
                metrics.memory_written,
                metrics.fast_entries,
                metrics.fpm_prototypes,
                metrics.fast_usage_mean,
                metrics.fast_utility_mean,
                metrics.fast_key_similarity_mean,
                metrics.fast_retrieval_similarity,
                metrics.fpm_usage_mean,
                metrics.fpm_stability_mean,
                metrics.fpm_retrieval_similarity,
                metrics.transition_consistency_loss,
                metrics.fast_gate_bias,
                metrics.fpm_gate_bias,
                metrics.deq_iterations,
                metrics.deq_iterations_without_memory,
                metrics.deq_iteration_delta,
                metrics.deq_residual,
                metrics.deq_residual_delta,
                metrics.deq_residual_loss,
                metrics.state_update_loss,
                metrics.memory_projection_loss,
                metrics.fast_retrieval_loss,
                metrics.fpm_retrieval_loss,
                metrics.fused_memory_loss,
                metrics.projected_query_similarity,
                metrics.projected_key_similarity,
                metrics.projected_value_rms,
                metrics.routing_entropy,
                metrics.slot_collapse_ratio,
                metrics.cross_read_sharpness,
                metrics.fast_gate_mean,
                metrics.fpm_gate_mean,
                metrics.h_rms
            );
        }
    }

    let avg_loss = total_loss / total_tokens.max(1) as f32;
    println!(
        "summary avg_loss={:.4} ppl_proxy={:.4}",
        avg_loss,
        avg_loss.exp()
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
