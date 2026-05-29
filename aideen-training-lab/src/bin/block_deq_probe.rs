use aideen_backbone::block_deq_model::{
    BlockDeqModel, BlockTrainConfig, DeqFieldMode, DeqMixerMode, FastValueMode,
    FpmConditioningMode, FpmGateRewardMode, FpmMode, FpmRetrievalQualityMode, FpmTargetMode,
    FpmTargetScaleMode, PreDeqInputContextMode, Tensor2,
};
use aideen_core::state::ArchitectureConfig;
use std::fs;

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
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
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

struct CorrStats {
    n: usize,
    sum_x: f64,
    sum_y: f64,
    sum_x2: f64,
    sum_y2: f64,
    sum_xy: f64,
}

impl CorrStats {
    fn new() -> Self {
        Self {
            n: 0,
            sum_x: 0.0,
            sum_y: 0.0,
            sum_x2: 0.0,
            sum_y2: 0.0,
            sum_xy: 0.0,
        }
    }

    fn add(&mut self, x: f32, y: f32) {
        let x = x as f64;
        let y = y as f64;
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        self.n += 1;
        self.sum_x += x;
        self.sum_y += y;
        self.sum_x2 += x * x;
        self.sum_y2 += y * y;
        self.sum_xy += x * y;
    }

    fn corr(&self) -> f32 {
        if self.n < 2 {
            return 0.0;
        }
        let n = self.n as f64;
        let cov = self.sum_xy - (self.sum_x * self.sum_y / n);
        let var_x = self.sum_x2 - (self.sum_x * self.sum_x / n);
        let var_y = self.sum_y2 - (self.sum_y * self.sum_y / n);
        if var_x <= 1.0e-12 || var_y <= 1.0e-12 {
            0.0
        } else {
            (cov / (var_x.sqrt() * var_y.sqrt())) as f32
        }
    }
}

fn main() {
    let batch = env_usize("AIDEEN_BLOCK_DEQ_BATCH", 2);
    let block_len = env_usize("AIDEEN_BLOCK_DEQ_K", 8);
    let steps = env_usize("AIDEEN_BLOCK_DEQ_STEPS", 4);
    let token_seed = env_usize("AIDEEN_BLOCK_DEQ_TOKEN_SEED", 0);
    let log_every = env_usize("AIDEEN_BLOCK_DEQ_LOG_EVERY", 1);
    let token_file = std::env::var("AIDEEN_BLOCK_DEQ_TOKEN_FILE").ok();
    let field_mode = std::env::var("AIDEEN_BLOCK_DEQ_MODE")
        .ok()
        .map(|v| DeqFieldMode::parse(&v))
        .unwrap_or(DeqFieldMode::Block);
    let use_memory = env_bool("AIDEEN_BLOCK_DEQ_MEMORY", false);
    let use_fpm_memory = env_bool("AIDEEN_BLOCK_DEQ_FPM", false);
    let slot_count = env_usize(
        "AIDEEN_BLOCK_DEQ_SLOTS",
        if matches!(field_mode, DeqFieldMode::Slots) {
            4
        } else {
            1
        },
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
    let train_pre_deq_context = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_PRE_DEQ_CONTEXT", false);
    let decoder_lr = env_f32("AIDEEN_BLOCK_DEQ_DECODER_LR", 0.25);
    let embed_lr = env_f32("AIDEEN_BLOCK_DEQ_EMBED_LR", 0.05);
    let deq_lr = env_f32("AIDEEN_BLOCK_DEQ_DEQ_LR", 0.01);
    let state_lr = env_f32("AIDEEN_BLOCK_DEQ_STATE_LR", 0.05);
    let memory_projection_lr = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_PROJ_LR", 0.01);
    let router_lr = env_f32("AIDEEN_BLOCK_DEQ_ROUTER_LR", 0.01);
    let cross_read_lr = env_f32("AIDEEN_BLOCK_DEQ_CROSS_READ_LR", 0.01);
    let fpm_operator_lr = env_f32("AIDEEN_BLOCK_DEQ_FPM_OPERATOR_LR", 0.01);
    let pre_deq_context_lr = env_f32("AIDEEN_BLOCK_DEQ_PRE_DEQ_CONTEXT_LR", 0.05);
    let gate_lr = env_f32("AIDEEN_BLOCK_DEQ_GATE_LR", 0.2);
    let memory_warmup_writes = env_usize("AIDEEN_BLOCK_DEQ_MEMORY_WARMUP_WRITES", 1);
    let memory_write_min_utility = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_WRITE_MIN_UTILITY", 0.0);
    let fpm_feed_min_score = std::env::var("AIDEEN_BLOCK_DEQ_FPM_FEED_MIN_SCORE")
        .ok()
        .map(|v| match v.trim().to_ascii_lowercase().as_str() {
            "-inf" | "-infinity" => f32::NEG_INFINITY,
            "inf" | "infinity" => f32::INFINITY,
            other => other.parse::<f32>().unwrap_or(0.25),
        })
        .unwrap_or(0.25);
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
    let fpm_gate_floor = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_FLOOR", 0.0);
    let fpm_gate_min_bandwidth = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_MIN_BANDWIDTH", 0.0);
    let fpm_gate_prior = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_PRIOR", 0.0);
    let fpm_gate_logit_offset = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_LOGIT_OFFSET", 0.0);
    let fpm_trainable_gate = env_bool("AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE", false);
    let fpm_gate_lr = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_LR", 0.01);
    let fpm_gate_reward_mode = std::env::var("AIDEEN_BLOCK_DEQ_FPM_GATE_REWARD_MODE")
        .ok()
        .map(|v| FpmGateRewardMode::from_str(&v))
        .unwrap_or(FpmGateRewardMode::Original);
    let fpm_marginal_admission = env_bool("AIDEEN_BLOCK_DEQ_FPM_MARGINAL_ADMISSION", false);
    let fpm_marginal_conflict_penalty =
        env_f32("AIDEEN_BLOCK_DEQ_FPM_MARGINAL_CONFLICT_PENALTY", 0.5);
    let fpm_marginal_redundancy_penalty =
        env_f32("AIDEEN_BLOCK_DEQ_FPM_MARGINAL_REDUNDANCY_PENALTY", 0.25);
    let fpm_marginal_novelty_bonus = env_f32("AIDEEN_BLOCK_DEQ_FPM_MARGINAL_NOVELTY_BONUS", 0.10);
    let fpm_batch_weighting = env_bool("AIDEEN_BLOCK_DEQ_FPM_BATCH_WEIGHTING", false);
    let fpm_batch_damping = env_bool("AIDEEN_BLOCK_DEQ_FPM_BATCH_DAMPING", false);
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
    let fpm_target_scale_mode = std::env::var("AIDEEN_BLOCK_DEQ_FPM_TARGET_SCALE")
        .ok()
        .map(|v| FpmTargetScaleMode::parse(&v))
        .unwrap_or(FpmTargetScaleMode::ReadCondition);
    let pre_deq_input_context_mode = std::env::var("AIDEEN_BLOCK_DEQ_PRE_DEQ_INPUT_CONTEXT")
        .ok()
        .map(|v| PreDeqInputContextMode::parse(&v))
        .unwrap_or(PreDeqInputContextMode::Raw);
    let fpm_retrieval_quality_mode = std::env::var("AIDEEN_BLOCK_DEQ_FPM_RETRIEVAL_QUALITY")
        .ok()
        .map(|v| FpmRetrievalQualityMode::parse(&v))
        .unwrap_or(FpmRetrievalQualityMode::Linear);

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
    let corpus_tokens = token_file
        .as_deref()
        .map(|path| load_corpus_tokens(path, config.vocab_size));
    let token_source = token_file.as_deref().unwrap_or("synthetic");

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
        train_pre_deq_context,
        decoder_lr,
        embed_lr,
        deq_lr,
        state_lr,
        memory_projection_lr,
        router_lr,
        cross_read_lr,
        fpm_operator_lr,
        pre_deq_context_lr,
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
        fpm_target_scale_mode,
        pre_deq_input_context_mode,
        fpm_retrieval_quality_mode,
        consolidate_fpm,
        fpm_conditional_gate,
        fpm_sim_low,
        fpm_sim_high,
        fpm_interf_max,
        fpm_cond_total_steps,
        fpm_gate_floor,
        fpm_gate_min_bandwidth,
        fpm_gate_prior,
        fpm_gate_logit_offset,
        fpm_trainable_gate,
        fpm_gate_lr,
        fpm_gate_reward_mode: fpm_gate_reward_mode.clone(),
        fpm_gate_gain: env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_GAIN", 100.0),
        fpm_marginal_admission,
        fpm_marginal_conflict_penalty,
        fpm_marginal_redundancy_penalty,
        fpm_marginal_novelty_bonus,
        fpm_batch_weighting,
        fpm_batch_damping,
    };
    let mut total_loss = 0.0f32;
    let mut total_tokens = 0usize;
    println!(
            "block_deq_probe mode={} slots={} proj_rank={} mixer={} fpm_mode={} batch={} block_len={} d={} vocab={} steps={} token_seed={} log_every={} token_source={} fast_memory={} fpm_memory={} value_mode={} fpm_target={} fpm_cond={} fpm_target_scale={} pre_deq_input_context={} train_decoder={} train_embedding={} train_deq={} train_state={} train_memory_proj={} train_router={} train_cross_read={} train_fpm_op={} train_pre_deq={} decoder_lr={} embed_lr={} deq_lr={} state_lr={} memory_proj_lr={} router_lr={} cross_read_lr={} fpm_op_lr={} pre_deq_lr={} gate_lr={} mem_warmup={} mem_write_min_utility={} fpm_feed_min_score={} mem_top_k={} mem_min_cosine={} mem_loss_w=({},{},{}) fpm_min_usage={} fpm_min_utility={} fpm_min_stability={} fpm_every={} consolidate_fpm={} fpm_gate_floor={} fpm_gate_min_bandwidth={} fpm_gate_prior={} fpm_gate_logit_offset={} fpm_gate_reward_mode={:?} fpm_trainable_gate={} fpm_gate_lr={}",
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
        token_seed,
        log_every,
        token_source,
        use_memory,
        use_fpm_memory,
        value_mode.label(),
        fpm_target_mode.label(),
        fpm_conditioning_mode.label(),
        fpm_target_scale_mode.label(),
        pre_deq_input_context_mode.label(),
        train_decoder,
        train_embedding,
        train_deq_transition,
        train_state_update,
        train_memory_projection,
        train_slot_router,
        train_cross_read,
        train_fpm_operator,
        train_pre_deq_context,
        decoder_lr,
        embed_lr,
        deq_lr,
        state_lr,
        memory_projection_lr,
        router_lr,
        cross_read_lr,
        fpm_operator_lr,
        pre_deq_context_lr,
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
        consolidate_fpm,
        fpm_gate_floor,
        fpm_gate_min_bandwidth,
        fpm_gate_prior,
        fpm_gate_logit_offset,
        fpm_gate_reward_mode,
        fpm_trainable_gate,
        fpm_gate_lr,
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
    let mut delta_fpm_pos_sum = 0.0f32;
    let mut delta_fpm_pos_count = 0usize;
    let mut delta_fpm_neg_sum = 0.0f32;
    let mut delta_fpm_neg_count = 0usize;
    let mut delta_fast_pos_sum = 0.0f32;
    let mut delta_fast_pos_count = 0usize;
    let mut delta_fast_neg_sum = 0.0f32;
    let mut delta_fast_neg_count = 0usize;
    let mut fpm_projected_sum = 0.0f32;
    let mut fpm_candidate_sum = 0.0f32;
    let mut fpm_candidate_accept_sum = 0.0f32;
    let mut fpm_feed_size_sum = 0.0f32;
    let mut fpm_consolidated_sum = 0.0f32;
    let mut fpm_consolidation_accept_sum = 0.0f32;
    let mut fpm_retrieval_sim_sum = 0.0f32;
    let mut fpm_retrieval_loss_sum = 0.0f32;
    let mut fpm_gate_mean_sum = 0.0f32;
    let mut fpm_util_sum = 0.0f32;
    let mut fpm_replay_util_sum = 0.0f32;
    let mut memory_util_sum = 0.0f32;
    let mut memory_util_sq_sum = 0.0f32;
    let mut memory_util_min = f32::INFINITY;
    let mut memory_util_max = f32::NEG_INFINITY;
    let mut memory_util_pos_count = 0usize;
    let mut fast_util_sum = 0.0f32;
    let mut fast_util_sq_sum = 0.0f32;
    let mut fast_util_min = f32::INFINITY;
    let mut fast_util_max = f32::NEG_INFINITY;
    let mut fast_util_pos_count = 0usize;
    let mut fpm_util_sq_sum = 0.0f32;
    let mut fpm_util_min = f32::INFINITY;
    let mut fpm_util_max = f32::NEG_INFINITY;
    let mut fpm_util_pos_count = 0usize;
    let mut fpm_replay_sq_sum = 0.0f32;
    let mut fpm_replay_min = f32::INFINITY;
    let mut fpm_replay_max = f32::NEG_INFINITY;
    let mut fpm_replay_pos_count = 0usize;
    let mut fpm_write_score_sum = 0.0f32;
    let mut fpm_target_rms_sum = 0.0f32;
    let mut fpm_conditioning_rms_sum = 0.0f32;
    let mut fpm_handoff_key_rms_sum = 0.0f32;
    let mut fpm_handoff_value_rms_sum = 0.0f32;
    let mut fpm_handoff_condition_rms_sum = 0.0f32;
    let mut fpm_handoff_read_condition_rms_sum = 0.0f32;
    let mut fpm_handoff_x_key_cos_sum = 0.0f32;
    let mut fpm_handoff_x_value_cos_sum = 0.0f32;
    let mut fpm_handoff_x_condition_cos_sum = 0.0f32;
    let mut fpm_handoff_x_read_condition_cos_sum = 0.0f32;
    let mut fpm_handoff_x_target_cos_sum = 0.0f32;
    let mut fpm_handoff_key_condition_cos_sum = 0.0f32;
    let mut fpm_handoff_write_read_condition_cos_sum = 0.0f32;
    let mut fpm_handoff_value_target_cos_sum = 0.0f32;
    let mut fpm_handoff_condition_target_cos_sum = 0.0f32;
    let mut fpm_handoff_read_condition_target_cos_sum = 0.0f32;
    let mut fpm_raw_op_rms_sum = 0.0f32;
    let mut fpm_op_rms_sum = 0.0f32;
    let mut memory_rms_sum = 0.0f32;
    let mut fpm_gated_rms_sum = 0.0f32;
    let mut fpm_component_rms_sum = 0.0f32;
    let mut fpm_gated_to_retrieved_sum = 0.0f32;
    let mut fpm_component_to_memory_sum = 0.0f32;
    let mut fpm_target_cos_sum = 0.0f32;
    let mut fpm_norm_mse_sum = 0.0f32;
    let mut fpm_useful_high_mse_sum = 0.0f32;
    let mut fpm_interf_sum = 0.0f32;
    let mut fpm_gate_heuristic_sum = 0.0f32;
    let mut fpm_gate_delta_sum = 0.0f32;
    let mut fpm_gate_multiplier_sum = 0.0f32;
    let mut fpm_gate_base_cap_sum = 0.0f32;
    let mut fpm_gate_cap_sum = 0.0f32;
    let mut fpm_gate_desired_sum = 0.0f32;
    let mut fpm_gate_policy_reward_sum = 0.0f32;
    let mut fpm_gate_fpm_bias_sum = 0.0f32;
    let mut fpm_marginal_score_sum = 0.0f32;
    let mut fpm_candidate_conflict_sum = 0.0f32;
    let mut fpm_candidate_novelty_sum = 0.0f32;
    let mut fpm_candidate_redundancy_sum = 0.0f32;
    let mut fpm_marginal_accept_sum = 0.0f32;
    let mut fpm_interf_before_sum = 0.0f32;
    let mut fpm_interf_after_sum = 0.0f32;
    let mut fpm_group_count_sum = 0.0f32;
    let mut fpm_group_size_sum = 0.0f32;
    let mut fpm_group_value_cos_sum = 0.0f32;
    let mut fpm_group_quality_sum = 0.0f32;
    let mut fpm_group_lr_scale_sum = 0.0f32;
    let mut fpm_group_lr_sum = 0.0f32;
    let mut fpm_group_lr_damp_sum = 0.0f32;
    let mut fpm_group_damped_lr_sum = 0.0f32;
    let mut pre_deq_input_rms_sum = 0.0f32;
    let mut pre_deq_input_cos_sum = 0.0f32;
    let mut pre_deq_input_shift_sum = 0.0f32;
    let mut pre_deq_alpha_entity_sum = 0.0f32;
    let mut pre_deq_rel_w_x_sum = 0.0f32;
    let mut pre_deq_rel_w_prev_sum = 0.0f32;
    let mut pre_deq_rel_w_next_sum = 0.0f32;
    let mut pre_deq_rel_w_block_sum = 0.0f32;
    let mut pre_deq_entity_entropy_sum = 0.0f32;
    let mut pre_deq_entity_util_std_sum = 0.0f32;
    let mut pre_deq_entity_collapse_sum = 0.0f32;
    let mut pre_deq_entity_top1_sum = 0.0f32;
    let mut pre_deq_entity_readback_cos_sum = 0.0f32;
    let mut pre_deq_entity_delta_rms_sum = 0.0f32;
    let mut pre_deq_context_train_loss_sum = 0.0f32;
    let mut ctx_sim_to_retr_adv = CorrStats::new();
    let mut ctx_interf_to_retr_adv = CorrStats::new();
    let mut ctx_cond_rms_to_retr_adv = CorrStats::new();
    let mut ctx_raw_op_rms_to_retr_adv = CorrStats::new();
    let mut ctx_op_rms_to_retr_adv = CorrStats::new();
    let mut ctx_gate_to_retr_adv = CorrStats::new();
    let mut ctx_stage_to_retr_adv = CorrStats::new();
    let mut ctx_sim_to_fpm_util = CorrStats::new();
    let mut ctx_interf_to_fpm_util = CorrStats::new();
    let mut ctx_cond_rms_to_fpm_util = CorrStats::new();
    let mut ctx_raw_op_rms_to_fpm_util = CorrStats::new();
    let mut ctx_op_rms_to_fpm_util = CorrStats::new();
    let mut ctx_gate_to_fpm_util = CorrStats::new();
    let mut ctx_stage_to_fpm_util = CorrStats::new();
    let mut post_fast_loss_to_retr_adv = CorrStats::new();
    let mut post_fpm_loss_to_retr_adv = CorrStats::new();
    let mut post_target_cos_to_retr_adv = CorrStats::new();
    let mut post_norm_mse_to_retr_adv = CorrStats::new();
    let first_third = steps / 3;
    let second_third = 2 * steps / 3;

    for step in 0..steps {
        let tokens = make_tokens(
            batch,
            block_len,
            step,
            config.vocab_size,
            token_seed,
            corpus_tokens.as_deref(),
        );
        let step_out =
            model.train_block_step(&tokens, batch, block_len, &h_curr, step, &train_config);
        let metrics = step_out.metrics;
        fpm_projected_sum += metrics.fpm_projected_count as f32;
        fpm_candidate_sum += metrics.fpm_candidate_count as f32;
        fpm_candidate_accept_sum += metrics.fpm_candidate_accept_rate;
        fpm_feed_size_sum += metrics.fpm_feed_count as f32;
        fpm_consolidated_sum += metrics.fpm_consolidated_count as f32;
        fpm_consolidation_accept_sum += metrics.fpm_consolidation_accept_rate;
        fpm_retrieval_sim_sum += metrics.fpm_retrieval_similarity;
        fpm_retrieval_loss_sum += metrics.fpm_retrieval_loss;
        fpm_gate_mean_sum += metrics.fpm_gate_mean;
        fpm_util_sum += metrics.fpm_utility;
        fpm_replay_util_sum += metrics.fpm_replay_utility;
        memory_util_sum += metrics.memory_utility;
        memory_util_sq_sum += metrics.memory_utility * metrics.memory_utility;
        memory_util_min = memory_util_min.min(metrics.memory_utility);
        memory_util_max = memory_util_max.max(metrics.memory_utility);
        if metrics.memory_utility > 0.0 {
            memory_util_pos_count += 1;
        }
        fast_util_sum += metrics.fast_utility;
        fast_util_sq_sum += metrics.fast_utility * metrics.fast_utility;
        fast_util_min = fast_util_min.min(metrics.fast_utility);
        fast_util_max = fast_util_max.max(metrics.fast_utility);
        if metrics.fast_utility > 0.0 {
            fast_util_pos_count += 1;
        }
        fpm_util_sq_sum += metrics.fpm_utility * metrics.fpm_utility;
        fpm_util_min = fpm_util_min.min(metrics.fpm_utility);
        fpm_util_max = fpm_util_max.max(metrics.fpm_utility);
        if metrics.fpm_utility > 0.0 {
            fpm_util_pos_count += 1;
        }
        fpm_replay_sq_sum += metrics.fpm_replay_utility * metrics.fpm_replay_utility;
        fpm_replay_min = fpm_replay_min.min(metrics.fpm_replay_utility);
        fpm_replay_max = fpm_replay_max.max(metrics.fpm_replay_utility);
        if metrics.fpm_replay_utility > 0.0 {
            fpm_replay_pos_count += 1;
        }
        fpm_write_score_sum += metrics.fpm_write_score;
        fpm_target_rms_sum += metrics.fpm_target_rms;
        fpm_conditioning_rms_sum += metrics.fpm_conditioning_rms;
        fpm_handoff_key_rms_sum += metrics.fpm_handoff_key_rms;
        fpm_handoff_value_rms_sum += metrics.fpm_handoff_value_rms;
        fpm_handoff_condition_rms_sum += metrics.fpm_handoff_condition_rms;
        fpm_handoff_read_condition_rms_sum += metrics.fpm_handoff_read_condition_rms;
        fpm_handoff_x_key_cos_sum += metrics.fpm_handoff_x_key_cosine;
        fpm_handoff_x_value_cos_sum += metrics.fpm_handoff_x_value_cosine;
        fpm_handoff_x_condition_cos_sum += metrics.fpm_handoff_x_condition_cosine;
        fpm_handoff_x_read_condition_cos_sum += metrics.fpm_handoff_x_read_condition_cosine;
        fpm_handoff_x_target_cos_sum += metrics.fpm_handoff_x_target_cosine;
        fpm_handoff_key_condition_cos_sum += metrics.fpm_handoff_key_condition_cosine;
        fpm_handoff_write_read_condition_cos_sum += metrics.fpm_handoff_write_read_condition_cosine;
        fpm_handoff_value_target_cos_sum += metrics.fpm_handoff_value_target_cosine;
        fpm_handoff_condition_target_cos_sum += metrics.fpm_handoff_condition_target_cosine;
        fpm_handoff_read_condition_target_cos_sum +=
            metrics.fpm_handoff_read_condition_target_cosine;
        fpm_raw_op_rms_sum += metrics.fpm_raw_operator_delta_rms;
        fpm_op_rms_sum += metrics.fpm_operator_delta_rms;
        memory_rms_sum += metrics.memory_rms;
        fpm_gated_rms_sum += metrics.fpm_gated_rms;
        fpm_component_rms_sum += metrics.fpm_memory_component_rms;
        fpm_gated_to_retrieved_sum += metrics.fpm_gated_to_retrieved_ratio;
        fpm_component_to_memory_sum += metrics.fpm_component_to_memory_ratio;
        fpm_target_cos_sum += metrics.fpm_operator_target_cosine;
        fpm_norm_mse_sum += metrics.fpm_operator_norm_mse;
        fpm_useful_high_mse_sum += metrics.fpm_useful_high_mse;
        fpm_interf_sum += metrics.fpm_interference_score;
        fpm_gate_heuristic_sum += metrics.fpm_gate_heuristic_m;
        fpm_gate_delta_sum += metrics.fpm_gate_learned_delta;
        fpm_gate_multiplier_sum += metrics.fpm_gate_multiplier;
        fpm_gate_base_cap_sum += metrics.fpm_gate_base_cap;
        fpm_gate_cap_sum += metrics.fpm_gate_cap;
        fpm_gate_desired_sum += metrics.fpm_gate_desired_mean;
        fpm_gate_policy_reward_sum += metrics.fpm_gate_policy_reward;
        fpm_gate_fpm_bias_sum += metrics.fpm_gate_bias;
        fpm_marginal_score_sum += metrics.fpm_marginal_score_mean;
        fpm_candidate_conflict_sum += metrics.fpm_candidate_conflict_mean;
        fpm_candidate_novelty_sum += metrics.fpm_candidate_novelty_mean;
        fpm_candidate_redundancy_sum += metrics.fpm_candidate_redundancy_mean;
        fpm_marginal_accept_sum += metrics.fpm_marginal_accept_rate;
        fpm_interf_before_sum += metrics.fpm_interference_before;
        fpm_interf_after_sum += metrics.fpm_interference_after;
        fpm_group_count_sum += metrics.fpm_group_count as f32;
        fpm_group_size_sum += metrics.fpm_group_size_mean;
        fpm_group_value_cos_sum += metrics.fpm_group_value_cosine_mean;
        fpm_group_quality_sum += metrics.fpm_group_quality_mean;
        fpm_group_lr_scale_sum += metrics.fpm_group_lr_scale_mean;
        fpm_group_lr_sum += metrics.fpm_group_lr_mean;
        fpm_group_lr_damp_sum += metrics.fpm_group_lr_damp_mean;
        fpm_group_damped_lr_sum += metrics.fpm_group_damped_lr_mean;
        pre_deq_input_rms_sum += metrics.pre_deq_input_rms;
        pre_deq_input_cos_sum += metrics.pre_deq_input_cosine;
        pre_deq_input_shift_sum += metrics.pre_deq_input_shift_rms;
        pre_deq_alpha_entity_sum += metrics.pre_deq_alpha_entity;
        pre_deq_rel_w_x_sum += metrics.pre_deq_rel_w_x;
        pre_deq_rel_w_prev_sum += metrics.pre_deq_rel_w_prev;
        pre_deq_rel_w_next_sum += metrics.pre_deq_rel_w_next;
        pre_deq_rel_w_block_sum += metrics.pre_deq_rel_w_block;
        pre_deq_entity_entropy_sum += metrics.pre_deq_entity_entropy;
        pre_deq_entity_util_std_sum += metrics.pre_deq_entity_utilization_std;
        pre_deq_entity_collapse_sum += metrics.pre_deq_entity_collapse_ratio;
        pre_deq_entity_top1_sum += metrics.pre_deq_entity_top1_confidence;
        pre_deq_entity_readback_cos_sum += metrics.pre_deq_entity_readback_cosine;
        pre_deq_entity_delta_rms_sum += metrics.pre_deq_entity_delta_rms;
        pre_deq_context_train_loss_sum += metrics.pre_deq_context_train_loss;
        let retrieval_advantage = ((metrics.fast_retrieval_loss - metrics.fpm_retrieval_loss)
            / (metrics.fast_retrieval_loss + metrics.fpm_retrieval_loss + 1.0e-6))
            .clamp(-1.0, 1.0);
        let stage_progress = step as f32 / steps.max(1) as f32;
        ctx_sim_to_retr_adv.add(metrics.fpm_retrieval_similarity, retrieval_advantage);
        ctx_interf_to_retr_adv.add(metrics.fpm_interference_score, retrieval_advantage);
        ctx_cond_rms_to_retr_adv.add(metrics.fpm_conditioning_rms, retrieval_advantage);
        ctx_raw_op_rms_to_retr_adv.add(metrics.fpm_raw_operator_delta_rms, retrieval_advantage);
        ctx_op_rms_to_retr_adv.add(metrics.fpm_operator_delta_rms, retrieval_advantage);
        ctx_gate_to_retr_adv.add(metrics.fpm_gate_mean, retrieval_advantage);
        ctx_stage_to_retr_adv.add(stage_progress, retrieval_advantage);
        ctx_sim_to_fpm_util.add(metrics.fpm_retrieval_similarity, metrics.fpm_utility);
        ctx_interf_to_fpm_util.add(metrics.fpm_interference_score, metrics.fpm_utility);
        ctx_cond_rms_to_fpm_util.add(metrics.fpm_conditioning_rms, metrics.fpm_utility);
        ctx_raw_op_rms_to_fpm_util.add(metrics.fpm_raw_operator_delta_rms, metrics.fpm_utility);
        ctx_op_rms_to_fpm_util.add(metrics.fpm_operator_delta_rms, metrics.fpm_utility);
        ctx_gate_to_fpm_util.add(metrics.fpm_gate_mean, metrics.fpm_utility);
        ctx_stage_to_fpm_util.add(stage_progress, metrics.fpm_utility);
        post_fast_loss_to_retr_adv.add(metrics.fast_retrieval_loss, retrieval_advantage);
        post_fpm_loss_to_retr_adv.add(metrics.fpm_retrieval_loss, retrieval_advantage);
        post_target_cos_to_retr_adv.add(metrics.fpm_operator_target_cosine, retrieval_advantage);
        post_norm_mse_to_retr_adv.add(metrics.fpm_operator_norm_mse, retrieval_advantage);
        total_loss += metrics.loss_pre * (batch * block_len) as f32;
        total_tokens += batch * block_len;
        h_curr = step_out.h_curr;

        let should_log_step = log_every > 0 && (step % log_every == 0 || step + 1 == steps);
        if should_log_step && train_decoder {
            println!(
                "step={} loss_pre={:.4} loss_train={:.4} loss_post={:.4} mem_utility={:.4} fast_utility={:.4} fpm_utility={:.4} mem_write_score={:.4} fpm_write_score={:.4} mem_write={} fast_entries={} fpm_feed={} fpm_proto={} fast_usage={:.3e} fast_util={:.3e} fast_merge={:.3e} key_sim={:.3e} fast_sim={:.3e} fpm_usage={:.3e} fpm_stab={:.3e} fpm_sim={:.3e} trans_cons={:.3e} gate_bias=({:.3e},{:.3e}) deq_iter={}/{} deq_iter_delta={} residual={:.3e} residual_delta={:.3e} deq_loss={:.3e} state_loss={:.3e} mem_proj_loss={:.3e} fast_loss={:.3e} fpm_loss={:.3e} fused_loss={:.3e} proj=({:.3e},{:.3e},{:.3e}) routing=({:.3e},{:.3e},{:.3e},{:.3e},{:.3e}) mix={:?} fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e} grad_z={:.3e} embed_grad={:.3e} fpm_proj={} fpm_feed_count={} fpm_cand={} fpm_acc={:.3e} fpm_cons={} fpm_cons_rate={:.3e} fpm_replay_util={:.3e} fast_ws_mean={:.3e} fast_ws_max={:.3e} feed_s_mean={:.3e} feed_s_max={:.3e} fpm_tgt_rms={:.3e} fpm_cond_rms={:.3e} fpm_raw_op_rms={:.3e} fpm_op_rms={:.3e} fpm_interf={:.3e}",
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
                metrics.fpm_projected_count,
                metrics.fpm_feed_count,
                metrics.fpm_candidate_count,
                metrics.fpm_candidate_accept_rate,
                metrics.fpm_consolidated_count,
                metrics.fpm_consolidation_accept_rate,
                metrics.fpm_replay_utility,
                metrics.fast_write_score_mean,
                metrics.fast_write_score_max,
                metrics.fpm_feed_score_mean,
                metrics.fpm_feed_score_max,
                metrics.fpm_target_rms,
                metrics.fpm_conditioning_rms,
                metrics.fpm_raw_operator_delta_rms,
                metrics.fpm_operator_delta_rms,
                metrics.fpm_interference_score
            );
        } else if should_log_step {
            println!(
                "step={} loss={:.4} mem_utility={:.4} fast_utility={:.4} fpm_utility={:.4} mem_write_score={:.4} fpm_write_score={:.4} mem_write={} fast_entries={} fpm_feed={} fpm_proto={} fast_usage={:.3e} fast_util={:.3e} fast_merge={:.3e} key_sim={:.3e} fast_sim={:.3e} fpm_usage={:.3e} fpm_stab={:.3e} fpm_sim={:.3e} trans_cons={:.3e} gate_bias=({:.3e},{:.3e}) deq_iter={}/{} deq_iter_delta={} residual={:.3e} residual_delta={:.3e} deq_loss={:.3e} state_loss={:.3e} mem_proj_loss={:.3e} fast_loss={:.3e} fpm_loss={:.3e} fused_loss={:.3e} proj=({:.3e},{:.3e},{:.3e}) routing=({:.3e},{:.3e},{:.3e},{:.3e},{:.3e}) mix={:?} fast_gate={:.3e} fpm_gate={:.3e} h_rms={:.3e} fpm_proj={} fpm_feed_count={} fpm_cand={} fpm_acc={:.3e} fpm_cons={} fpm_cons_rate={:.3e} fpm_replay_util={:.3e} fast_ws_mean={:.3e} fast_ws_max={:.3e} feed_s_mean={:.3e} feed_s_max={:.3e} fpm_tgt_rms={:.3e} fpm_cond_rms={:.3e} fpm_raw_op_rms={:.3e} fpm_op_rms={:.3e} fpm_interf={:.3e}",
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
                metrics.fpm_projected_count,
                metrics.fpm_feed_count,
                metrics.fpm_candidate_count,
                metrics.fpm_candidate_accept_rate,
                metrics.fpm_consolidated_count,
                metrics.fpm_consolidation_accept_rate,
                metrics.fpm_replay_utility,
                metrics.fast_write_score_mean,
                metrics.fast_write_score_max,
                metrics.fpm_feed_score_mean,
                metrics.fpm_feed_score_max,
                metrics.fpm_target_rms,
                metrics.fpm_conditioning_rms,
                metrics.fpm_raw_operator_delta_rms,
                metrics.fpm_operator_delta_rms,
                metrics.fpm_interference_score
            );
        }

        let fpm_util = metrics.fpm_utility;
        b_total.add(fpm_util);
        // Per-step gate diagnostics can be suppressed without dropping summary stats.
        if fpm_trainable_gate {
            if should_log_step {
                println!(
                "gate_diag step={} reward_mode={:?} heuristic_m={:.4} learned_delta={:+.4} multiplier={:.4} reward_ema={:.6} policy_reward={:+.6} cond_baseline={:+.6} g_m={:+.6} g_u={:+.6} lambda={:.6}",
                step,
                fpm_gate_reward_mode,
                metrics.fpm_gate_heuristic_m,
                metrics.fpm_gate_learned_delta,
                metrics.fpm_gate_multiplier,
                model.fpm_gate_reward_ema,
                metrics.fpm_gate_policy_reward,
                metrics.fpm_gate_cond_baseline,
                metrics.fpm_gate_g_m,
                metrics.fpm_gate_g_u,
                metrics.fpm_gate_lambda,
            );
            }
            // Phase 6E: conditional advantage routing diagnostics
            if should_log_step
                && matches!(
                    fpm_gate_reward_mode,
                    FpmGateRewardMode::ConditionalAdvantage
                        | FpmGateRewardMode::ConditionalBalanced
                )
            {
                println!(
                "cond_adv_ema step={} ema_pos_fast={:+.6} ema_neg_fast={:+.6} ema_high_sim={:+.6} ema_low_sim={:+.6} ema_early={:+.6} ema_mid={:+.6} ema_late={:+.6}",
                step,
                model.fpm_gate_ema_pos_fast,
                model.fpm_gate_ema_neg_fast,
                model.fpm_gate_ema_high_sim,
                model.fpm_gate_ema_low_sim,
                model.fpm_gate_ema_early,
                model.fpm_gate_ema_mid,
                model.fpm_gate_ema_late,
            );
            }
            let d = metrics.fpm_gate_learned_delta;
            delta_sum += d;
            delta_abs_sum += d.abs();
            delta_sq_sum += d * d;
            delta_min = delta_min.min(d);
            delta_max = delta_max.max(d);
            delta_count += 1;
            if d > 0.0 {
                delta_pos_count += 1;
            } else if d < 0.0 {
                delta_neg_count += 1;
            }
            if metrics.fpm_utility > 0.0 {
                delta_fpm_pos_sum += d;
                delta_fpm_pos_count += 1;
            } else if metrics.fpm_utility < 0.0 {
                delta_fpm_neg_sum += d;
                delta_fpm_neg_count += 1;
            }
            if metrics.fast_utility > 0.0 {
                delta_fast_pos_sum += d;
                delta_fast_pos_count += 1;
            } else {
                delta_fast_neg_sum += d;
                delta_fast_neg_count += 1;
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
            for d in delta_early
                .iter()
                .chain(delta_mid.iter())
                .chain(delta_late.iter())
            {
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
        println!("  reward_ema        = {:+.6}", model.fpm_gate_reward_ema);
        if matches!(
            fpm_gate_reward_mode,
            FpmGateRewardMode::ConditionalAdvantage | FpmGateRewardMode::ConditionalBalanced
        ) {
            let delta_when_fpm_pos = if delta_fpm_pos_count > 0 {
                delta_fpm_pos_sum / delta_fpm_pos_count as f32
            } else {
                0.0
            };
            let delta_when_fpm_neg = if delta_fpm_neg_count > 0 {
                delta_fpm_neg_sum / delta_fpm_neg_count as f32
            } else {
                0.0
            };
            let delta_when_fast_pos = if delta_fast_pos_count > 0 {
                delta_fast_pos_sum / delta_fast_pos_count as f32
            } else {
                0.0
            };
            let delta_when_fast_neg = if delta_fast_neg_count > 0 {
                delta_fast_neg_sum / delta_fast_neg_count as f32
            } else {
                0.0
            };
            println!("--- Phase 6E Routing Diagnostics ---");
            println!("delta_when_fpm_pos={:+.6}", delta_when_fpm_pos);
            println!("delta_when_fpm_neg={:+.6}", delta_when_fpm_neg);
            println!(
                "delta_good_minus_bad={:+.6}",
                delta_when_fpm_pos - delta_when_fpm_neg
            );
            println!("delta_when_fast_pos={:+.6}", delta_when_fast_pos);
            println!("delta_when_fast_neg={:+.6}", delta_when_fast_neg);
        }
    }
    let steps_f = steps.max(1) as f32;
    let fpm_proj_avg = fpm_projected_sum / steps_f;
    let fpm_cand_avg = fpm_candidate_sum / steps_f;
    let fpm_accept_avg = fpm_candidate_accept_sum / steps_f;
    let fpm_feed_avg = fpm_feed_size_sum / steps_f;
    let fpm_cons_avg = fpm_consolidated_sum / steps_f;
    let fpm_cons_accept_avg = fpm_consolidation_accept_sum / steps_f;
    let fpm_retr_sim_avg = fpm_retrieval_sim_sum / steps_f;
    let fpm_retr_loss_avg = fpm_retrieval_loss_sum / steps_f;
    let fpm_gate_avg = fpm_gate_mean_sum / steps_f;
    let fpm_util_avg = fpm_util_sum / steps_f;
    let fpm_replay_avg = fpm_replay_util_sum / steps_f;
    let memory_util_avg = memory_util_sum / steps_f;
    let fast_util_avg = fast_util_sum / steps_f;
    let memory_util_std = (memory_util_sq_sum / steps_f - memory_util_avg * memory_util_avg)
        .max(0.0)
        .sqrt();
    let fast_util_std = (fast_util_sq_sum / steps_f - fast_util_avg * fast_util_avg)
        .max(0.0)
        .sqrt();
    let fpm_util_std = (fpm_util_sq_sum / steps_f - fpm_util_avg * fpm_util_avg)
        .max(0.0)
        .sqrt();
    let fpm_replay_std = (fpm_replay_sq_sum / steps_f - fpm_replay_avg * fpm_replay_avg)
        .max(0.0)
        .sqrt();
    let memory_util_pos_rate = memory_util_pos_count as f32 / steps_f;
    let fast_util_pos_rate = fast_util_pos_count as f32 / steps_f;
    let fpm_util_pos_rate = fpm_util_pos_count as f32 / steps_f;
    let fpm_replay_pos_rate = fpm_replay_pos_count as f32 / steps_f;
    let fpm_write_avg = fpm_write_score_sum / steps_f;
    let fpm_target_rms_avg = fpm_target_rms_sum / steps_f;
    let fpm_conditioning_rms_avg = fpm_conditioning_rms_sum / steps_f;
    let fpm_handoff_key_rms_avg = fpm_handoff_key_rms_sum / steps_f;
    let fpm_handoff_value_rms_avg = fpm_handoff_value_rms_sum / steps_f;
    let fpm_handoff_condition_rms_avg = fpm_handoff_condition_rms_sum / steps_f;
    let fpm_handoff_read_condition_rms_avg = fpm_handoff_read_condition_rms_sum / steps_f;
    let fpm_handoff_x_key_cos_avg = fpm_handoff_x_key_cos_sum / steps_f;
    let fpm_handoff_x_value_cos_avg = fpm_handoff_x_value_cos_sum / steps_f;
    let fpm_handoff_x_condition_cos_avg = fpm_handoff_x_condition_cos_sum / steps_f;
    let fpm_handoff_x_read_condition_cos_avg = fpm_handoff_x_read_condition_cos_sum / steps_f;
    let fpm_handoff_x_target_cos_avg = fpm_handoff_x_target_cos_sum / steps_f;
    let fpm_handoff_key_condition_cos_avg = fpm_handoff_key_condition_cos_sum / steps_f;
    let fpm_handoff_write_read_condition_cos_avg =
        fpm_handoff_write_read_condition_cos_sum / steps_f;
    let fpm_handoff_value_target_cos_avg = fpm_handoff_value_target_cos_sum / steps_f;
    let fpm_handoff_condition_target_cos_avg = fpm_handoff_condition_target_cos_sum / steps_f;
    let fpm_handoff_read_condition_target_cos_avg =
        fpm_handoff_read_condition_target_cos_sum / steps_f;
    let fpm_raw_op_rms_avg = fpm_raw_op_rms_sum / steps_f;
    let fpm_op_rms_avg = fpm_op_rms_sum / steps_f;
    let memory_rms_avg = memory_rms_sum / steps_f;
    let fpm_gated_rms_avg = fpm_gated_rms_sum / steps_f;
    let fpm_component_rms_avg = fpm_component_rms_sum / steps_f;
    let fpm_gated_to_retrieved_avg = fpm_gated_to_retrieved_sum / steps_f;
    let fpm_component_to_memory_avg = fpm_component_to_memory_sum / steps_f;
    let fpm_target_cos_avg = fpm_target_cos_sum / steps_f;
    let fpm_norm_mse_avg = fpm_norm_mse_sum / steps_f;
    let fpm_useful_high_mse_rate = fpm_useful_high_mse_sum / steps_f;
    let fpm_interf_avg = fpm_interf_sum / steps_f;
    let fpm_gate_heuristic_avg = fpm_gate_heuristic_sum / steps_f;
    let fpm_gate_delta_avg = fpm_gate_delta_sum / steps_f;
    let fpm_gate_multiplier_avg = fpm_gate_multiplier_sum / steps_f;
    let fpm_gate_base_cap_avg = fpm_gate_base_cap_sum / steps_f;
    let fpm_gate_cap_avg = fpm_gate_cap_sum / steps_f;
    let fpm_gate_desired_avg = fpm_gate_desired_sum / steps_f;
    let fpm_gate_policy_reward_avg = fpm_gate_policy_reward_sum / steps_f;
    let fpm_gate_fpm_bias_avg = fpm_gate_fpm_bias_sum / steps_f;
    let fpm_marginal_score_avg = fpm_marginal_score_sum / steps_f;
    let fpm_candidate_conflict_avg = fpm_candidate_conflict_sum / steps_f;
    let fpm_candidate_novelty_avg = fpm_candidate_novelty_sum / steps_f;
    let fpm_candidate_redundancy_avg = fpm_candidate_redundancy_sum / steps_f;
    let fpm_marginal_accept_avg = fpm_marginal_accept_sum / steps_f;
    let fpm_interf_before_avg = fpm_interf_before_sum / steps_f;
    let fpm_interf_after_avg = fpm_interf_after_sum / steps_f;
    let fpm_group_count_avg = fpm_group_count_sum / steps_f;
    let fpm_group_size_avg = fpm_group_size_sum / steps_f;
    let fpm_group_value_cos_avg = fpm_group_value_cos_sum / steps_f;
    let fpm_group_quality_avg = fpm_group_quality_sum / steps_f;
    let fpm_group_lr_scale_avg = fpm_group_lr_scale_sum / steps_f;
    let fpm_group_lr_avg = fpm_group_lr_sum / steps_f;
    let fpm_group_lr_damp_avg = fpm_group_lr_damp_sum / steps_f;
    let fpm_group_damped_lr_avg = fpm_group_damped_lr_sum / steps_f;
    let pre_deq_input_rms_avg = pre_deq_input_rms_sum / steps_f;
    let pre_deq_input_cos_avg = pre_deq_input_cos_sum / steps_f;
    let pre_deq_input_shift_avg = pre_deq_input_shift_sum / steps_f;
    let pre_deq_alpha_entity_avg = pre_deq_alpha_entity_sum / steps_f;
    let pre_deq_rel_w_x_avg = pre_deq_rel_w_x_sum / steps_f;
    let pre_deq_rel_w_prev_avg = pre_deq_rel_w_prev_sum / steps_f;
    let pre_deq_rel_w_next_avg = pre_deq_rel_w_next_sum / steps_f;
    let pre_deq_rel_w_block_avg = pre_deq_rel_w_block_sum / steps_f;
    let pre_deq_entity_entropy_avg = pre_deq_entity_entropy_sum / steps_f;
    let pre_deq_entity_util_std_avg = pre_deq_entity_util_std_sum / steps_f;
    let pre_deq_entity_collapse_avg = pre_deq_entity_collapse_sum / steps_f;
    let pre_deq_entity_top1_avg = pre_deq_entity_top1_sum / steps_f;
    let pre_deq_entity_readback_cos_avg = pre_deq_entity_readback_cos_sum / steps_f;
    let pre_deq_entity_delta_rms_avg = pre_deq_entity_delta_rms_sum / steps_f;
    let pre_deq_context_train_loss_avg = pre_deq_context_train_loss_sum / steps_f;
    let fpm_rms_ratio = if fpm_target_rms_avg > 0.0 {
        fpm_op_rms_avg / fpm_target_rms_avg
    } else {
        0.0
    };
    let fpm_cond_to_target_ratio = if fpm_target_rms_avg > 0.0 {
        fpm_conditioning_rms_avg / fpm_target_rms_avg
    } else {
        0.0
    };
    let fpm_raw_to_cond_ratio = if fpm_conditioning_rms_avg > 0.0 {
        fpm_raw_op_rms_avg / fpm_conditioning_rms_avg
    } else {
        0.0
    };
    println!("--- FPM Pipeline Diagnostics ---");
    println!(
        "  pipeline_counts: projected_per_step={:.3} admitted_per_step={:.3} admit_rate={:.3} feed_size_avg={:.3} consolidated_per_step={:.3} cons_accept_rate={:.3}",
        fpm_proj_avg, fpm_cand_avg, fpm_accept_avg, fpm_feed_avg, fpm_cons_avg, fpm_cons_accept_avg
    );
    println!(
        "  pipeline_scores: write_score_avg={:+.6} replay_util_avg={:+.6} retrieval_sim_avg={:.6} retrieval_loss_avg={:.6} utility_avg={:+.6}",
        fpm_write_avg, fpm_replay_avg, fpm_retr_sim_avg, fpm_retr_loss_avg, fpm_util_avg
    );
    println!("--- Memory Utility Volatility Diagnostics ---");
    println!(
        "  utility_volatility: memory_avg={:+.6} memory_std={:.6} memory_min={:+.6} memory_max={:+.6} memory_pos_rate={:.3} fast_avg={:+.6} fast_std={:.6} fast_min={:+.6} fast_max={:+.6} fast_pos_rate={:.3}",
        memory_util_avg,
        memory_util_std,
        memory_util_min,
        memory_util_max,
        memory_util_pos_rate,
        fast_util_avg,
        fast_util_std,
        fast_util_min,
        fast_util_max,
        fast_util_pos_rate
    );
    println!(
        "  fpm_utility_volatility: utility_avg={:+.6} utility_std={:.6} utility_min={:+.6} utility_max={:+.6} utility_pos_rate={:.3} replay_avg={:+.6} replay_std={:.6} replay_min={:+.6} replay_max={:+.6} replay_pos_rate={:.3}",
        fpm_util_avg,
        fpm_util_std,
        fpm_util_min,
        fpm_util_max,
        fpm_util_pos_rate,
        fpm_replay_avg,
        fpm_replay_std,
        fpm_replay_min,
        fpm_replay_max,
        fpm_replay_pos_rate
    );
    println!(
        "  pipeline_shapes: target_rms_avg={:.6} conditioning_rms_avg={:.6} cond_to_target_rms={:.6} raw_op_rms_avg={:.6} raw_to_cond_rms={:.6} op_rms_avg={:.6} op_to_target_rms={:.6} interference_avg={:.6} gate_mean_avg={:.6}",
        fpm_target_rms_avg, fpm_conditioning_rms_avg, fpm_cond_to_target_ratio, fpm_raw_op_rms_avg, fpm_raw_to_cond_ratio, fpm_op_rms_avg, fpm_rms_ratio, fpm_interf_avg, fpm_gate_avg
    );
    println!("--- FPM Handoff Diagnostics ---");
    println!(
        "  handoff_cos: x_key={:+.6} x_projected_value={:+.6} x_write_condition={:+.6} x_read_condition={:+.6} x_target={:+.6}",
        fpm_handoff_x_key_cos_avg,
        fpm_handoff_x_value_cos_avg,
        fpm_handoff_x_condition_cos_avg,
        fpm_handoff_x_read_condition_cos_avg,
        fpm_handoff_x_target_cos_avg,
    );
    println!(
        "  handoff_align: key_write_condition={:+.6} write_read_condition={:+.6} projected_value_target={:+.6} write_condition_target={:+.6} read_condition_target={:+.6}",
        fpm_handoff_key_condition_cos_avg,
        fpm_handoff_write_read_condition_cos_avg,
        fpm_handoff_value_target_cos_avg,
        fpm_handoff_condition_target_cos_avg,
        fpm_handoff_read_condition_target_cos_avg,
    );
    println!(
        "  handoff_rms: key={:.6} projected_value={:.6} write_condition={:.6} read_condition={:.6} target={:.6} projected_value_to_target={:.6} write_condition_to_target={:.6} read_condition_to_target={:.6}",
        fpm_handoff_key_rms_avg,
        fpm_handoff_value_rms_avg,
        fpm_handoff_condition_rms_avg,
        fpm_handoff_read_condition_rms_avg,
        fpm_target_rms_avg,
        fpm_handoff_value_rms_avg / fpm_target_rms_avg.max(1.0e-6),
        fpm_handoff_condition_rms_avg / fpm_target_rms_avg.max(1.0e-6),
        fpm_handoff_read_condition_rms_avg / fpm_target_rms_avg.max(1.0e-6),
    );
    println!("--- FPM Signal Flow Diagnostics ---");
    println!(
        "  signal_flow: raw_op_rms={:.6} retrieved_rms={:.6} gated_rms={:.6} memory_component_rms={:.6} memory_rms={:.6}",
        fpm_raw_op_rms_avg, fpm_op_rms_avg, fpm_gated_rms_avg, fpm_component_rms_avg, memory_rms_avg
    );
    println!(
        "  signal_ratios: gated_to_retrieved={:.6} component_to_memory={:.6} ce_gain_no_fpm={:+.6}",
        fpm_gated_to_retrieved_avg, fpm_component_to_memory_avg, fpm_util_avg
    );
    println!("--- FPM Utility Alignment Diagnostics ---");
    println!(
        "  utility_alignment: target_cosine={:+.6} norm_mse={:.6} useful_high_mse_rate={:.6}",
        fpm_target_cos_avg, fpm_norm_mse_avg, fpm_useful_high_mse_rate
    );
    println!("--- FPM Gate Control Diagnostics ---");
    println!(
        "  gate_control: base_cap={:.6} learned_cap={:.6} desired_fpm={:.6} actual_gate={:.6} actual_to_cap={:.6} actual_to_desired={:.6}",
        fpm_gate_base_cap_avg,
        fpm_gate_cap_avg,
        fpm_gate_desired_avg,
        fpm_gate_avg,
        fpm_gate_avg / fpm_gate_cap_avg.max(1.0e-6),
        fpm_gate_avg / fpm_gate_desired_avg.max(1.0e-6),
    );
    println!(
        "  gate_actor: heuristic_m={:.6} learned_delta={:+.6} multiplier={:.6} fpm_bias={:+.6} policy_reward={:+.6}",
        fpm_gate_heuristic_avg,
        fpm_gate_delta_avg,
        fpm_gate_multiplier_avg,
        fpm_gate_fpm_bias_avg,
        fpm_gate_policy_reward_avg,
    );
    println!("--- FPM Gate Context Alignment Diagnostics ---");
    println!(
        "  ctx_corr_retrieval_adv: fpm_sim={:+.6} interference={:+.6} conditioning_rms={:+.6} raw_op_rms={:+.6} op_rms={:+.6} gate_mean={:+.6} stage={:+.6}",
        ctx_sim_to_retr_adv.corr(),
        ctx_interf_to_retr_adv.corr(),
        ctx_cond_rms_to_retr_adv.corr(),
        ctx_raw_op_rms_to_retr_adv.corr(),
        ctx_op_rms_to_retr_adv.corr(),
        ctx_gate_to_retr_adv.corr(),
        ctx_stage_to_retr_adv.corr(),
    );
    println!(
        "  ctx_corr_fpm_utility: fpm_sim={:+.6} interference={:+.6} conditioning_rms={:+.6} raw_op_rms={:+.6} op_rms={:+.6} gate_mean={:+.6} stage={:+.6}",
        ctx_sim_to_fpm_util.corr(),
        ctx_interf_to_fpm_util.corr(),
        ctx_cond_rms_to_fpm_util.corr(),
        ctx_raw_op_rms_to_fpm_util.corr(),
        ctx_op_rms_to_fpm_util.corr(),
        ctx_gate_to_fpm_util.corr(),
        ctx_stage_to_fpm_util.corr(),
    );
    println!(
        "  post_corr_retrieval_adv: fast_loss={:+.6} fpm_loss={:+.6} target_cosine={:+.6} norm_mse={:+.6}",
        post_fast_loss_to_retr_adv.corr(),
        post_fpm_loss_to_retr_adv.corr(),
        post_target_cos_to_retr_adv.corr(),
        post_norm_mse_to_retr_adv.corr(),
    );
    println!("--- Pre-DEQ Input Context Diagnostics ---");
    println!(
        "  pre_deq_input: mode={} input_rms={:.6} input_raw_cosine={:+.6} input_shift_rms={:.6} alpha_entity={:+.6} rel_w=({:+.3},{:+.3},{:+.3},{:+.3}) train_loss={:.6}",
        pre_deq_input_context_mode.label(),
        pre_deq_input_rms_avg,
        pre_deq_input_cos_avg,
        pre_deq_input_shift_avg,
        pre_deq_alpha_entity_avg,
        pre_deq_rel_w_x_avg,
        pre_deq_rel_w_prev_avg,
        pre_deq_rel_w_next_avg,
        pre_deq_rel_w_block_avg,
        pre_deq_context_train_loss_avg,
    );
    println!(
        "  pre_deq_entity: entropy={:.6} util_std={:.6} collapse={:.6} top1={:.6} readback_cosine={:+.6} delta_rms={:.6}",
        pre_deq_entity_entropy_avg,
        pre_deq_entity_util_std_avg,
        pre_deq_entity_collapse_avg,
        pre_deq_entity_top1_avg,
        pre_deq_entity_readback_cos_avg,
        pre_deq_entity_delta_rms_avg,
    );
    println!("--- Phase 7A Marginal Admission Diagnostics ---");
    println!(
        "  marginal_admission: enabled={} marginal_score_avg={:+.6} conflict_avg={:.6} novelty_avg={:.6} redundancy_avg={:.6} marginal_accept_rate={:.6}",
        fpm_marginal_admission,
        fpm_marginal_score_avg,
        fpm_candidate_conflict_avg,
        fpm_candidate_novelty_avg,
        fpm_candidate_redundancy_avg,
        fpm_marginal_accept_avg,
    );
    println!(
        "  marginal_interference: before={:.6} after={:.6} delta={:+.6}",
        fpm_interf_before_avg,
        fpm_interf_after_avg,
        fpm_interf_after_avg - fpm_interf_before_avg
    );
    println!("--- Phase 7B Batch Weighting Calibration ---");
    println!(
        "  group_weighting_probe: groups_per_step={:.3} group_size_avg={:.3} value_cosine_avg={:+.6} group_quality_avg={:.6} lr_scale_probe_avg={:.6} lr_probe_avg={:.6} lr_damp_probe_avg={:.6} damped_lr_probe_avg={:.6}",
        fpm_group_count_avg,
        fpm_group_size_avg,
        fpm_group_value_cos_avg,
        fpm_group_quality_avg,
        fpm_group_lr_scale_avg,
        fpm_group_lr_avg,
        fpm_group_lr_damp_avg,
        fpm_group_damped_lr_avg,
    );
}

fn make_tokens(
    batch: usize,
    block_len: usize,
    step: usize,
    vocab: usize,
    token_seed: usize,
    corpus_tokens: Option<&[u32]>,
) -> Vec<u32> {
    let mut out = vec![0u32; batch * block_len];
    if let Some(tokens) = corpus_tokens {
        let len = tokens.len().max(1);
        for b in 0..batch {
            for k in 0..block_len {
                let idx = (token_seed + step * block_len + k + b * block_len) % len;
                out[b * block_len + k] = tokens[idx] % vocab.max(1) as u32;
            }
        }
        return out;
    }
    for b in 0..batch {
        for k in 0..block_len {
            out[b * block_len + k] =
                ((token_seed + step * block_len + k + b * 7) % vocab.max(1)) as u32;
        }
    }
    out
}

fn load_corpus_tokens(path: &str, vocab: usize) -> Vec<u32> {
    let bytes =
        fs::read(path).unwrap_or_else(|err| panic!("failed to read token file {}: {}", path, err));
    let vocab = vocab.max(1) as u32;
    let tokens: Vec<u32> = bytes
        .into_iter()
        .filter(|byte| !byte.is_ascii_control() || *byte == b'\n' || *byte == b'\t')
        .map(|byte| byte as u32 % vocab)
        .collect();
    if tokens.is_empty() {
        panic!("token file {} produced no corpus tokens", path);
    }
    tokens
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
