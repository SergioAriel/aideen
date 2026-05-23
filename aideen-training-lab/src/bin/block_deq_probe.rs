use aideen_backbone::block_deq_model::{
    BlockDeqModel, BlockTrainConfig, DeqFieldMode, DeqMixerMode, FastValueMode,
    FpmConditioningMode, FpmMode, FpmTargetMode, Tensor2,
};
use aideen_core::state::ArchitectureConfig;

struct BucketStats {
    values: Vec<f32>,
}

impl BucketStats {
    fn new() -> Self {
        Self { values: Vec::new() }
    }

    fn add(&mut self, val: f32) {
        self.values.push(val);
    }

    fn print(&self, name: &str) {
        let count = self.values.len();
        if count == 0 {
            println!("  {}: count=0", name);
            return;
        }
        let sum: f32 = self.values.iter().sum();
        let mean = sum / count as f32;
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut pos = 0;
        let mut neg = 0;
        let mut zero = 0;
        for &v in &self.values {
            if v < min { min = v; }
            if v > max { max = v; }
            if v > 1.0e-7 {
                pos += 1;
            } else if v < -1.0e-7 {
                neg += 1;
            } else {
                zero += 1;
            }
        }
        println!(
            "  {}: count={} mean={:+.6} min={:+.6} max={:+.6} pos={} neg={} zero={}",
            name, count, mean, min, max, pos, neg, zero
        );
    }
}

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
    let slot_count = env_usize(
        "AIDEEN_BLOCK_DEQ_SLOTS",
        if matches!(field_mode, DeqFieldMode::Slots) { 4 } else { 1 },
    );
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
    let fpm_feed_min_score = std::env::var("AIDEEN_BLOCK_DEQ_FPM_FEED_MIN_SCORE")
        .ok()
        .map(|v| match v.trim().to_ascii_lowercase().as_str() {
            "-inf" | "-infinity" => f32::NEG_INFINITY,
            "inf" | "infinity" => f32::INFINITY,
            other => other.parse::<f32>().unwrap_or(-0.25),
        })
        .unwrap_or(-0.25);
    let memory_retrieval_top_k = env_usize("AIDEEN_BLOCK_DEQ_MEMORY_TOP_K", 1);
    let memory_retrieval_min_cosine = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_MIN_COSINE", 0.0);
    let memory_loss_weight_projection = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_LOSS_PROJ", 1.0);
    let memory_loss_weight_retrieval = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_LOSS_RETR", 1.0);
    let memory_loss_weight_fused = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_LOSS_FUSED", 1.0);
    let fpm_min_usage = env_f32("AIDEEN_BLOCK_DEQ_FPM_MIN_USAGE", 1.0);
    let fpm_min_utility = env_f32("AIDEEN_BLOCK_DEQ_FPM_MIN_UTILITY", 1.0e-6);
    let fpm_min_stability = env_f32("AIDEEN_BLOCK_DEQ_FPM_MIN_STABILITY", 0.35);
    let fpm_consolidate_every = env_usize("AIDEEN_BLOCK_DEQ_FPM_CONSOLIDATE_EVERY", 2);
    let consolidate_fpm = env_bool("AIDEEN_BLOCK_DEQ_CONSOLIDATE_FPM", use_fpm_memory);
    let fpm_conditional_gate = env_bool("AIDEEN_BLOCK_DEQ_FPM_CONDITIONAL_GATE", false);
    let fpm_sim_low = env_f32("AIDEEN_BLOCK_DEQ_FPM_SIM_LOW", 0.50);
    let fpm_sim_high = env_f32("AIDEEN_BLOCK_DEQ_FPM_SIM_HIGH", 0.80);
    let fpm_interf_max = env_f32("AIDEEN_BLOCK_DEQ_FPM_INTERF_MAX", 0.15);
    let fpm_cond_total_steps = env_usize("AIDEEN_BLOCK_DEQ_FPM_COND_TOTAL_STEPS", steps);
    let fpm_trainable_gate = env_bool("AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE", false);
    let fpm_gate_lr = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_LR", 0.01);
    let value_mode = std::env::var("AIDEEN_BLOCK_DEQ_VALUE_MODE")
        .ok()
        .map(|v| FastValueMode::parse(&v))
        .unwrap_or_else(|| match field_mode {
            DeqFieldMode::Slots => FastValueMode::TokenZDeltaHSlotSummary,
            DeqFieldMode::Block => FastValueMode::DeltaH,
        });
    let fpm_target_mode = std::env::var("AIDEEN_BLOCK_DEQ_FPM_TARGET")
        .ok()
        .map(|v| FpmTargetMode::parse(&v))
        .unwrap_or(FpmTargetMode::SmoothedDeltaH);
    let fpm_conditioning_mode = std::env::var("AIDEEN_BLOCK_DEQ_FPM_COND")
        .ok()
        .map(|v| FpmConditioningMode::parse(&v))
        .unwrap_or_else(|| match field_mode {
            DeqFieldMode::Slots => FpmConditioningMode::QueryState,
            DeqFieldMode::Block => FpmConditioningMode::TokenState,
        });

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
        fpm_feed_min_score,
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
        fpm_target_mode,
        fpm_conditioning_mode,
        consolidate_fpm,
        fpm_conditional_gate,
        fpm_sim_low,
        fpm_sim_high,
        fpm_interf_max,
        fpm_cond_total_steps,
        fpm_trainable_gate,
        fpm_gate_lr,
    };
    let mut total_loss = 0.0f32;
    let mut total_tokens = 0usize;
    println!(
        "block_deq_probe mode={} slots={} proj_rank={} mixer={} fpm_mode={} batch={} block_len={} d={} vocab={} steps={} fast_memory={} fpm_memory={} value_mode={} fpm_target={} fpm_cond={} train_decoder={} train_embedding={} train_deq={} train_state={} train_memory_proj={} train_router={} train_cross_read={} train_fpm_op={} decoder_lr={} embed_lr={} deq_lr={} state_lr={} memory_proj_lr={} router_lr={} cross_read_lr={} fpm_op_lr={} gate_lr={} mem_warmup={} mem_write_min_utility={} fpm_feed_min_score={} mem_top_k={} mem_min_cosine={} mem_loss_w=({},{},{}) fpm_min_usage={} fpm_min_utility={} fpm_min_stability={} fpm_every={} consolidate_fpm={}",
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
        fpm_target_mode.label(),
        fpm_conditioning_mode.label(),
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
        fpm_feed_min_score,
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

    // Read environment buckets
    let fpm_sim_bucket = env_f32("AIDEEN_BLOCK_DEQ_FPM_SIM_BUCKET", 0.5);
    let fpm_interf_bucket = env_f32("AIDEEN_BLOCK_DEQ_FPM_INTERF_BUCKET", 0.15);
    let fpm_gate_bucket = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_BUCKET", 0.05);

    let mut b_fast_pos = BucketStats::new();
    let mut b_fast_neg_mild = BucketStats::new();
    let mut b_fast_neg_strong = BucketStats::new();

    let mut b_sim_high = BucketStats::new();
    let mut b_sim_low = BucketStats::new();

    let mut b_interf_high = BucketStats::new();
    let mut b_interf_low = BucketStats::new();

    let mut b_gate_high = BucketStats::new();
    let mut b_gate_low = BucketStats::new();

    let mut b_stage_early = BucketStats::new();
    let mut b_stage_mid = BucketStats::new();
    let mut b_stage_late = BucketStats::new();
    let mut b_total = BucketStats::new();

    // Phase 6C: learned_delta aggregate stats (histogram + std + sign counts)
    let mut delta_sum = 0.0f32;
    let mut delta_abs_sum = 0.0f32;
    let mut delta_min = f32::MAX;
    let mut delta_max = f32::MIN;
    let mut delta_count = 0usize;
    let mut delta_sq_sum = 0.0f32;
    let mut delta_pos_count = 0usize;
    let mut delta_neg_count = 0usize;
    let mut delta_early: Vec<f32> = Vec::new();
    let mut delta_mid: Vec<f32> = Vec::new();
    let mut delta_late: Vec<f32> = Vec::new();
    let first_third = steps / 3;
    let second_third = 2 * steps / 3;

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
                "step={} loss_pre={:.4} loss_train={:.4} loss_post={:.4} mem_utility={:.4} fast_utility={:.4} fpm_utility={:.4} mem_write_score={:.4} fpm_write_score={:.4} mem_write={} fast_entries={} fpm_feed={} fpm_proto={} fast_usage={:.3e} fast_util={:.3e} fast_merge={:.3e} key_sim={:.3e} fast_sim={:.3e} fpm_usage={:.3e} fpm_stab={:.3e} fpm_sim={:.3e} trans_cons={:.3e} gate_bias=({:.3e},{:.3e}) deq_iter={}/{} deq_iter_delta={} residual={:.3e} residual_delta={:.3e} deq_loss={:.3e} state_loss={:.3e} mem_proj_loss={:.3e} fast_loss={:.3e} fpm_loss={:.3e} fused_loss={:.3e} proj=({:.3e},{:.3e},{:.3e}) routing=({:.3e},{:.3e},{:.3e},{:.3e},{:.3e}) mix={:?} fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e} grad_z={:.3e} embed_grad={:.3e} fpm_feed_count={} fpm_cand={} fpm_cons={} fpm_cons_rate={:.3e} fpm_replay_util={:.3e} fast_ws_mean={:.3e} fast_ws_max={:.3e} feed_s_mean={:.3e} feed_s_max={:.3e} fpm_tgt_rms={:.3e} fpm_op_rms={:.3e} fpm_interf={:.3e}",
                step,
                metrics.loss_pre,
                metrics.loss_train,
                metrics.loss_post,
                metrics.memory_utility,
                metrics.fast_utility,
                metrics.fpm_utility,
                metrics.memory_write_score,
                metrics.fpm_write_score,
                metrics.memory_written,
                metrics.fast_entries,
                metrics.fpm_feed_entries,
                metrics.fpm_prototypes,
                metrics.fast_usage_mean,
                metrics.fast_utility_mean,
                metrics.fast_merge_rate,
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
                metrics.slot_coverage,
                metrics.slot_load_balance_std,
                metrics.cross_read_sharpness,
                metrics.value_mix_weights,
                metrics.fast_gate_mean,
                metrics.fpm_gate_mean,
                metrics.h_rms,
                metrics.grad_z_rms,
                metrics.embed_grad_rms,
                metrics.fpm_feed_count,
                metrics.fpm_candidate_count,
                metrics.fpm_consolidated_count,
                metrics.fpm_consolidation_accept_rate,
                metrics.fpm_replay_utility,
                metrics.fast_write_score_mean,
                metrics.fast_write_score_max,
                metrics.fpm_feed_score_mean,
                metrics.fpm_feed_score_max,
                metrics.fpm_target_rms,
                metrics.fpm_operator_delta_rms,
                metrics.fpm_interference_score
            );
        } else {
            println!(
                "step={} loss={:.4} mem_utility={:.4} fast_utility={:.4} fpm_utility={:.4} mem_write_score={:.4} fpm_write_score={:.4} mem_write={} fast_entries={} fpm_feed={} fpm_proto={} fast_usage={:.3e} fast_util={:.3e} fast_merge={:.3e} key_sim={:.3e} fast_sim={:.3e} fpm_usage={:.3e} fpm_stab={:.3e} fpm_sim={:.3e} trans_cons={:.3e} gate_bias=({:.3e},{:.3e}) deq_iter={}/{} deq_iter_delta={} residual={:.3e} residual_delta={:.3e} deq_loss={:.3e} state_loss={:.3e} mem_proj_loss={:.3e} fast_loss={:.3e} fpm_loss={:.3e} fused_loss={:.3e} proj=({:.3e},{:.3e},{:.3e}) routing=({:.3e},{:.3e},{:.3e},{:.3e},{:.3e}) mix={:?} fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e} fpm_feed_count={} fpm_cand={} fpm_cons={} fpm_cons_rate={:.3e} fpm_replay_util={:.3e} fast_ws_mean={:.3e} fast_ws_max={:.3e} feed_s_mean={:.3e} feed_s_max={:.3e} fpm_tgt_rms={:.3e} fpm_op_rms={:.3e} fpm_interf={:.3e}",
                step,
                metrics.loss_pre,
                metrics.memory_utility,
                metrics.fast_utility,
                metrics.fpm_utility,
                metrics.memory_write_score,
                metrics.fpm_write_score,
                metrics.memory_written,
                metrics.fast_entries,
                metrics.fpm_feed_entries,
                metrics.fpm_prototypes,
                metrics.fast_usage_mean,
                metrics.fast_utility_mean,
                metrics.fast_merge_rate,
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
                metrics.slot_coverage,
                metrics.slot_load_balance_std,
                metrics.cross_read_sharpness,
                metrics.value_mix_weights,
                metrics.fast_gate_mean,
                metrics.fpm_gate_mean,
                metrics.h_rms,
                metrics.fpm_feed_count,
                metrics.fpm_candidate_count,
                metrics.fpm_consolidated_count,
                metrics.fpm_consolidation_accept_rate,
                metrics.fpm_replay_utility,
                metrics.fast_write_score_mean,
                metrics.fast_write_score_max,
                metrics.fpm_feed_score_mean,
                metrics.fpm_feed_score_max,
                metrics.fpm_target_rms,
                metrics.fpm_operator_delta_rms,
                metrics.fpm_interference_score
            );
        }

        let fpm_util = metrics.fpm_utility;
        b_total.add(fpm_util);
        // log per-step gate diagnostics when trainable gate is active
        if fpm_trainable_gate {
            println!(
                "gate_diag step={} heuristic_m={:.4} learned_delta={:+.4} multiplier={:.4}",
                step,
                metrics.fpm_gate_heuristic_m,
                metrics.fpm_gate_learned_delta,
                metrics.fpm_gate_multiplier,
            );
            let d = metrics.fpm_gate_learned_delta;
            delta_sum += d;
            delta_abs_sum += d.abs();
            delta_sq_sum += d * d;
            delta_min = delta_min.min(d);
            delta_max = delta_max.max(d);
            delta_count += 1;
            if d > 0.01 {
                delta_pos_count += 1;
            } else if d < -0.01 {
                delta_neg_count += 1;
            }
            if step < first_third {
                delta_early.push(d);
            } else if step < second_third {
                delta_mid.push(d);
            } else {
                delta_late.push(d);
            }
        }

        // 1. Fast Utility sign buckets
        if metrics.fast_utility > 0.0 {
            b_fast_pos.add(fpm_util);
        } else if metrics.fast_utility >= -0.01 {
            b_fast_neg_mild.add(fpm_util);
        } else {
            b_fast_neg_strong.add(fpm_util);
        }

        // 2. Retrieval Similarity buckets
        if metrics.fpm_retrieval_similarity >= fpm_sim_bucket {
            b_sim_high.add(fpm_util);
        } else {
            b_sim_low.add(fpm_util);
        }

        // 3. Interference buckets
        if metrics.fpm_interference_score >= fpm_interf_bucket {
            b_interf_high.add(fpm_util);
        } else {
            b_interf_low.add(fpm_util);
        }

        // 4. Gating buckets
        if metrics.fpm_gate_mean >= fpm_gate_bucket {
            b_gate_high.add(fpm_util);
        } else {
            b_gate_low.add(fpm_util);
        }

        // 5. Dynamic stage buckets
        let first_third = steps / 3;
        let second_third = 2 * steps / 3;
        if step < first_third {
            b_stage_early.add(fpm_util);
        } else if step < second_third {
            b_stage_mid.add(fpm_util);
        } else {
            b_stage_late.add(fpm_util);
        }
    }

    let avg_loss = total_loss / total_tokens.max(1) as f32;
    println!(
        "summary avg_loss={:.4} ppl_proxy={:.4}",
        avg_loss,
        avg_loss.exp()
    );

    println!("--- Conditional FPM Utility Analysis ---");
    b_total.print("total             ");
    b_fast_pos.print("fast_pos          ");
    b_fast_neg_mild.print("fast_neg_mild     ");
    b_fast_neg_strong.print("fast_neg_strong   ");
    b_sim_high.print(&format!("sim_high (>={:.2}) ", fpm_sim_bucket));
    b_sim_low.print(&format!("sim_low  (<{:.2})  ", fpm_sim_bucket));
    b_interf_high.print(&format!("interf_high(>={:.2})", fpm_interf_bucket));
    b_interf_low.print(&format!("interf_low (<{:.2})", fpm_interf_bucket));
    b_gate_high.print(&format!("gate_high (>={:.2})", fpm_gate_bucket));
    b_gate_low.print(&format!("gate_low  (<{:.2}) ", fpm_gate_bucket));
    b_stage_early.print("stage_early (1/3) ");
    b_stage_mid.print("stage_mid   (2/3) ");
    b_stage_late.print("stage_late  (3/3) ");

    if fpm_trainable_gate {
        let n = delta_count.max(1) as f32;
        let mean = delta_sum / n;
        let std = ((delta_sq_sum / n) - (mean * mean)).max(0.0).sqrt();
        let pos_pct = delta_pos_count as f32 / n * 100.0;
        let neg_pct = delta_neg_count as f32 / n * 100.0;
        println!("--- Phase 6C Learned Gate Summary ---");
        println!(
            "  learned_delta: mean={:+.6} abs_mean={:.6} std={:.6} min={:+.6} max={:+.6} (n={})",
            mean,
            delta_abs_sum / n,
            std,
            if delta_count > 0 { delta_min } else { 0.0 },
            if delta_count > 0 { delta_max } else { 0.0 },
            delta_count,
        );
        println!(
            "  sign_distribution: pos={} ({:.1}%) neg={} ({:.1}%)",
            delta_pos_count, pos_pct, delta_neg_count, neg_pct,
        );
        // Histogram: 10 bins from delta_min to delta_max
        if delta_count > 0 && delta_max > delta_min {
            let bin_count = 10usize;
            let bin_width = (delta_max - delta_min) / bin_count as f32;
            let mut bins = vec![0usize; bin_count];
            for d in delta_early.iter().chain(delta_mid.iter()).chain(delta_late.iter()) {
                let idx = ((d - delta_min) / bin_width).floor() as usize;
                bins[idx.min(bin_count - 1)] += 1;
            }
            println!("  histogram ({} bins, width={:.6}):", bin_count, bin_width);
            for (i, count) in bins.iter().enumerate() {
                let lo = delta_min + i as f32 * bin_width;
                let hi = lo + bin_width;
                let bar = "#".repeat((*count as f32 / n * 50.0).round() as usize);
                println!("    [{:+.4}, {:+.4}): {:4} {}", lo, hi, count, bar);
            }
        }
        // Distribution by stage
        let early_n = delta_early.len().max(1) as f32;
        let mid_n = delta_mid.len().max(1) as f32;
        let late_n = delta_late.len().max(1) as f32;
        println!("  stage_distribution:");
        println!(
            "    early (0-{}): mean={:+.6} n={}",
            first_third,
            delta_early.iter().sum::<f32>() / early_n,
            delta_early.len(),
        );
        println!(
            "    mid ({}-{}): mean={:+.6} n={}",
            first_third,
            second_third,
            delta_mid.iter().sum::<f32>() / mid_n,
            delta_mid.len(),
        );
        println!(
            "    late ({}-{}): mean={:+.6} n={}",
            second_third,
            steps,
            delta_late.iter().sum::<f32>() / late_n,
            delta_late.len(),
        );
        println!("--- Phase 6C Learned Gate Weights ---");
        println!("  bias              = {:+.6}", model.fpm_gate_bias);
        println!("  w_sim             = {:+.6}", model.fpm_gate_w_sim);
        println!("  w_fast_loss       = {:+.6}", model.fpm_gate_w_fast_loss);
        println!("  w_stage           = {:+.6}", model.fpm_gate_w_stage);
        println!("  w_op_rms          = {:+.6}", model.fpm_gate_w_op_rms);
        println!("  w_gate_curr       = {:+.6}", model.fpm_gate_w_gate_curr);
    }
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
