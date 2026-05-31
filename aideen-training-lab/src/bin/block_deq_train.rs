use aideen_backbone::block_deq_model::{
    block_cross_entropy_loss, BlockDeqModel, BlockTrainConfig, DeqFieldMode, DeqMixerMode,
    FastValueMode, FpmConditioningMode, FpmGateRewardMode, FpmMode, FpmRetrievalQualityMode,
    FpmTargetMode, FpmTargetScaleMode, PreDeqInputContextMode, Tensor2,
};
use aideen_backbone::tokenizer::Tokenizer;
use aideen_core::state::ArchitectureConfig;
use std::io::Write;
use std::{env, fs};

#[derive(Clone, Copy, Debug)]
enum TokenMode {
    Byte,
    ByteMod,
    Char,
    Bpe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValMode {
    Offset,
    Fixed,
}

impl ValMode {
    fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fixed" | "static" | "same" => Self::Fixed,
            "offset" | "rolling" | "online" => Self::Offset,
            other => panic!("unknown AIDEEN_BLOCK_DEQ_VAL_MODE={}", other),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Offset => "offset",
            Self::Fixed => "fixed",
        }
    }

    fn data_offset(self, checkpoint_step: usize, fixed_offset: usize) -> usize {
        match self {
            Self::Offset => checkpoint_step,
            Self::Fixed => fixed_offset,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct MetricAverages {
    steps: usize,
    loss_pre: f32,
    loss_train: f32,
    loss_post: f32,
    fpm_utility: f32,
    fpm_replay_utility: f32,
    fpm_retrieval_loss: f32,
    fpm_retrieval_similarity: f32,
    fpm_projected: f32,
    fpm_feed_entries: f32,
    fpm_candidates: f32,
    fpm_consolidated: f32,
    fpm_accept_rate: f32,
    fpm_consolidation_rate: f32,
    fpm_gate_mean: f32,
    fpm_gate_cap: f32,
    fpm_gate_desired: f32,
    fpm_gate_policy_reward: f32,
    fpm_raw_op_rms: f32,
    fpm_op_rms: f32,
    fpm_gated_rms: f32,
    memory_rms: f32,
    target_cosine: f32,
    useful_high_mse: f32,
    functional_loss_gain: f32,
    functional_usefulness: f32,
    functional_residual_rms: f32,
    functional_target_rms: f32,
    functional_target_cosine: f32,
    functional_bootstrap_active: f32,
    pre_deq_train_loss: f32,
    pre_deq_alpha_entity: f32,
}

#[derive(Clone, Debug, Default)]
struct FrozenFpmAblationAverages {
    steps: usize,
    loss_on: f32,
    loss_off: f32,
    fpm_gate_on: f32,
    fpm_gated_rms_on: f32,
    memory_rms_on: f32,
    target_cosine_on: f32,
}

impl MetricAverages {
    fn add(&mut self, m: &aideen_backbone::block_deq_model::BlockTrainMetrics) {
        self.steps += 1;
        self.loss_pre += m.loss_pre;
        self.loss_train += m.loss_train;
        self.loss_post += m.loss_post;
        self.fpm_utility += m.fpm_utility;
        self.fpm_replay_utility += m.fpm_replay_utility;
        self.fpm_retrieval_loss += m.fpm_retrieval_loss;
        self.fpm_retrieval_similarity += m.fpm_retrieval_similarity;
        self.fpm_projected += m.fpm_projected_count as f32;
        self.fpm_feed_entries += m.fpm_feed_count as f32;
        self.fpm_candidates += m.fpm_candidate_count as f32;
        self.fpm_consolidated += m.fpm_consolidated_count as f32;
        self.fpm_accept_rate += m.fpm_candidate_accept_rate;
        self.fpm_consolidation_rate += m.fpm_consolidation_accept_rate;
        self.fpm_gate_mean += m.fpm_gate_mean;
        self.fpm_gate_cap += m.fpm_gate_cap;
        self.fpm_gate_desired += m.fpm_gate_desired_mean;
        self.fpm_gate_policy_reward += m.fpm_gate_policy_reward;
        self.fpm_raw_op_rms += m.fpm_raw_operator_delta_rms;
        self.fpm_op_rms += m.fpm_operator_delta_rms;
        self.fpm_gated_rms += m.fpm_gated_rms;
        self.memory_rms += m.memory_rms;
        self.target_cosine += m.fpm_operator_target_cosine;
        self.useful_high_mse += m.fpm_useful_high_mse;
        self.functional_loss_gain += m.fpm_functional_loss_gain;
        self.functional_usefulness += m.fpm_functional_usefulness;
        self.functional_residual_rms += m.fpm_functional_residual_rms;
        self.functional_target_rms += m.fpm_functional_target_rms;
        self.functional_target_cosine += m.fpm_functional_target_cosine;
        self.functional_bootstrap_active += m.fpm_functional_bootstrap_active;
        self.pre_deq_train_loss += m.pre_deq_context_train_loss;
        self.pre_deq_alpha_entity += m.pre_deq_alpha_entity;
    }

    fn scale(mut self) -> Self {
        let denom = self.steps.max(1) as f32;
        self.loss_pre /= denom;
        self.loss_train /= denom;
        self.loss_post /= denom;
        self.fpm_utility /= denom;
        self.fpm_replay_utility /= denom;
        self.fpm_retrieval_loss /= denom;
        self.fpm_retrieval_similarity /= denom;
        self.fpm_projected /= denom;
        self.fpm_feed_entries /= denom;
        self.fpm_candidates /= denom;
        self.fpm_consolidated /= denom;
        self.fpm_accept_rate /= denom;
        self.fpm_consolidation_rate /= denom;
        self.fpm_gate_mean /= denom;
        self.fpm_gate_cap /= denom;
        self.fpm_gate_desired /= denom;
        self.fpm_gate_policy_reward /= denom;
        self.fpm_raw_op_rms /= denom;
        self.fpm_op_rms /= denom;
        self.fpm_gated_rms /= denom;
        self.memory_rms /= denom;
        self.target_cosine /= denom;
        self.useful_high_mse /= denom;
        self.functional_loss_gain /= denom;
        self.functional_usefulness /= denom;
        self.functional_residual_rms /= denom;
        self.functional_target_rms /= denom;
        self.functional_target_cosine /= denom;
        self.functional_bootstrap_active /= denom;
        self.pre_deq_train_loss /= denom;
        self.pre_deq_alpha_entity /= denom;
        self
    }

    fn print(&self, label: &str) {
        println!(
            "{} steps={} loss_pre={:.4} loss_train={:.4} loss_post={:.4} ppl_proxy={:.4}",
            label,
            self.steps,
            self.loss_pre,
            self.loss_train,
            self.loss_post,
            self.loss_post.exp()
        );
        println!(
            "  fpm: utility={:+.6} replay_utility={:+.6} retrieval_loss={:.6} retrieval_sim={:.6}",
            self.fpm_utility,
            self.fpm_replay_utility,
            self.fpm_retrieval_loss,
            self.fpm_retrieval_similarity
        );
        println!(
            "  pipeline: projected={:.3} candidates={:.3} feed_entries={:.3} consolidated={:.3} accept_rate={:.3} cons_rate={:.3}",
            self.fpm_projected,
            self.fpm_candidates,
            self.fpm_feed_entries,
            self.fpm_consolidated,
            self.fpm_accept_rate,
            self.fpm_consolidation_rate
        );
        println!(
            "  gate: mean={:.6} learned_cap={:.6} desired={:.6} policy_reward={:+.6}",
            self.fpm_gate_mean,
            self.fpm_gate_cap,
            self.fpm_gate_desired,
            self.fpm_gate_policy_reward
        );
        println!(
            "  signal: raw_op_rms={:.6} op_rms={:.6} gated_rms={:.6} memory_rms={:.6} target_cosine={:+.6} useful_high_mse={:.6}",
            self.fpm_raw_op_rms,
            self.fpm_op_rms,
            self.fpm_gated_rms,
            self.memory_rms,
            self.target_cosine,
            self.useful_high_mse
        );
        println!(
            "  functional: loss_gain={:+.6} usefulness={:.6} residual_rms={:.6} target_rms={:.6} target_cosine={:+.6} bootstrap_active={:.3}",
            self.functional_loss_gain,
            self.functional_usefulness,
            self.functional_residual_rms,
            self.functional_target_rms,
            self.functional_target_cosine,
            self.functional_bootstrap_active
        );
        println!(
            "  pre_deq: train_loss={:.6} alpha_entity={:+.6}",
            self.pre_deq_train_loss, self.pre_deq_alpha_entity
        );
    }

    fn print_at_step(&self, label: &str, step: usize) {
        self.print(&format!("{} step={}", label, step));
    }
}

impl FrozenFpmAblationAverages {
    fn add(
        &mut self,
        loss_on: f32,
        loss_off: f32,
        out_on: &aideen_backbone::block_deq_model::ModelBlockOutput,
    ) {
        self.steps += 1;
        self.loss_on += loss_on;
        self.loss_off += loss_off;
        self.fpm_gate_on += out_on.fpm_gate_mean;
        self.fpm_gated_rms_on += out_on.fpm_gated_rms;
        self.memory_rms_on += out_on.memory_rms;
        self.target_cosine_on += out_on.fpm_retrieval_similarity;
    }

    fn scale(mut self) -> Self {
        let denom = self.steps.max(1) as f32;
        self.loss_on /= denom;
        self.loss_off /= denom;
        self.fpm_gate_on /= denom;
        self.fpm_gated_rms_on /= denom;
        self.memory_rms_on /= denom;
        self.target_cosine_on /= denom;
        self
    }

    fn print(&self, label: &str) {
        let delta = self.loss_off - self.loss_on;
        println!(
            "{} steps={} loss_fpm_on={:.4} ppl_fpm_on={:.4} loss_fpm_off={:.4} ppl_fpm_off={:.4} delta_off_minus_on={:+.6}",
            label,
            self.steps,
            self.loss_on,
            self.loss_on.exp(),
            self.loss_off,
            self.loss_off.exp(),
            delta,
        );
        println!(
            "  frozen_fpm: gate_on={:.6} gated_rms_on={:.6} memory_rms_on={:.6} retrieval_sim_on={:.6}",
            self.fpm_gate_on,
            self.fpm_gated_rms_on,
            self.memory_rms_on,
            self.target_cosine_on,
        );
    }
}

fn main() {
    let corpus_path = env::args()
        .skip(1)
        .find(|arg| !arg.starts_with('-'))
        .or_else(|| env::var("AIDEEN_BLOCK_DEQ_CORPUS").ok())
        .unwrap_or_else(|| {
            eprintln!("usage: cargo run -p aideen-training --bin block_deq_train -- <corpus.txt>");
            std::process::exit(2);
        });

    let corpus = fs::read_to_string(&corpus_path)
        .unwrap_or_else(|err| panic!("failed to read corpus {}: {}", corpus_path, err));
    let token_mode = parse_token_mode(&env_string("AIDEEN_BLOCK_DEQ_TOKENIZER", "char"));
    let tokenizer_file = env::var("AIDEEN_BLOCK_DEQ_TOKENIZER_FILE").ok();
    let requested_vocab = env_usize("AIDEEN_BLOCK_DEQ_VOCAB", 0);
    let block_len = env_usize("AIDEEN_BLOCK_DEQ_K", 32);
    let batch = env_usize("AIDEEN_BLOCK_DEQ_BATCH", 2);
    let steps = env_usize("AIDEEN_BLOCK_DEQ_STEPS", 2000);
    let val_steps = env_usize("AIDEEN_BLOCK_DEQ_VAL_STEPS", 64);
    let eval_every = env_usize("AIDEEN_BLOCK_DEQ_EVAL_EVERY", 500);
    let val_mode = ValMode::parse(&env_string("AIDEEN_BLOCK_DEQ_VAL_MODE", "offset"));
    let val_fixed_offset = env_usize("AIDEEN_BLOCK_DEQ_VAL_FIXED_OFFSET", 0);
    let log_every = env_usize("AIDEEN_BLOCK_DEQ_LOG_EVERY", 100);
    let token_seed = env_usize("AIDEEN_BLOCK_DEQ_TOKEN_SEED", 0);
    let train_split = env_f32("AIDEEN_BLOCK_DEQ_TRAIN_SPLIT", 0.95).clamp(0.50, 0.99);

    let (tokens, vocab_size, token_source) = encode_corpus(
        &corpus,
        token_mode,
        tokenizer_file.as_deref(),
        requested_vocab,
    );
    if tokens.len() < block_len + 2 {
        panic!(
            "corpus produced only {} tokens; need at least {}",
            tokens.len(),
            block_len + 2
        );
    }
    let split_idx = ((tokens.len() as f32) * train_split) as usize;
    let split_idx = split_idx.clamp(block_len + 2, tokens.len().saturating_sub(block_len + 2));
    let train_tokens = &tokens[..split_idx];
    let val_tokens = &tokens[split_idx..];

    let mut config = ArchitectureConfig {
        d_r: env_usize("AIDEEN_BLOCK_DEQ_D", 32),
        vocab_size,
        ctx_len: block_len,
        max_deq_iters: env_usize("AIDEEN_BLOCK_DEQ_ITERS", 8),
        deq_epsilon: env_f32("AIDEEN_BLOCK_DEQ_EPS", 1.0e-4),
        ..ArchitectureConfig::default()
    };
    config.h_slots = env_usize("AIDEEN_BLOCK_DEQ_SLOTS", 4).max(1);

    let mut model = BlockDeqModel::new(
        &config,
        env_usize("AIDEEN_BLOCK_DEQ_FAST_ENTRIES", 512),
        env_usize("AIDEEN_BLOCK_DEQ_FPM_PROTOTYPES", 32),
    );
    let train_config = make_train_config(config.h_slots, steps);
    let mut h_curr = Tensor2::zeros(batch, config.d_r);
    let mut train_avg = MetricAverages::default();
    let mut best_val: Option<(usize, MetricAverages)> = None;
    let mut best_model: Option<(usize, MetricAverages, BlockDeqModel)> = None;
    let started_at = std::time::Instant::now();

    println!(
        "block_deq_train corpus={} token_source={} tokens={} train_tokens={} val_tokens={} vocab={} batch={} block_len={} d={} slots={} steps={} val_steps={} val_mode={} val_fixed_offset={} token_seed={}",
        corpus_path,
        token_source,
        tokens.len(),
        train_tokens.len(),
        val_tokens.len(),
        config.vocab_size,
        batch,
        block_len,
        config.d_r,
        config.h_slots,
        steps,
        val_steps,
        val_mode.label(),
        val_fixed_offset,
        token_seed
    );
    println!(
        "config memory={} fpm={} consolidate_fpm={} gate_reward={:?} target={} functional_mix={:.3} cond={} target_scale={} pre_deq={} train_decoder={} train_embedding={}",
        train_config.use_memory,
        train_config.use_fpm_memory,
        train_config.consolidate_fpm,
        train_config.fpm_gate_reward_mode,
        train_config.fpm_target_mode.label(),
        train_config.fpm_functional_mix,
        train_config.fpm_conditioning_mode.label(),
        train_config.fpm_target_scale_mode.label(),
        train_config.pre_deq_input_context_mode.label(),
        train_config.train_decoder,
        train_config.train_embedding,
    );

    for step in 0..steps {
        let (inputs, targets) =
            make_next_token_batch(train_tokens, batch, block_len, step, token_seed);
        let out = model.train_block_step_with_targets(
            &inputs,
            &targets,
            batch,
            block_len,
            &h_curr,
            step,
            &train_config,
        );
        h_curr = out.h_curr;
        train_avg.add(&out.metrics);

        let step_no = step + 1;
        if log_every > 0 && step_no % log_every == 0 {
            let elapsed = started_at.elapsed().as_secs_f32().max(1.0e-6);
            let steps_per_sec = step_no as f32 / elapsed;
            println!(
                "step={} elapsed_s={:.1} steps_per_sec={:.3} loss_pre={:.4} loss_post={:.4} fpm_loss={:.6} gate={:.4} desired={:.4} util={:+.6}",
                step_no,
                elapsed,
                steps_per_sec,
                out.metrics.loss_pre,
                out.metrics.loss_post,
                out.metrics.fpm_retrieval_loss,
                out.metrics.fpm_gate_mean,
                out.metrics.fpm_gate_desired_mean,
                out.metrics.fpm_utility,
            );
            let _ = std::io::stdout().flush();
        }
        if eval_every > 0 && step_no % eval_every == 0 {
            let val = evaluate(
                &model,
                val_tokens,
                batch,
                block_len,
                val_steps,
                step_no,
                val_mode.data_offset(step_no, val_fixed_offset),
                &train_config,
                config.d_r,
            );
            val.print_at_step("val", step_no);
            if update_best_val(&mut best_val, step_no, &val) {
                best_model = Some((step_no, val.clone(), model.clone()));
            }
        }
    }

    train_avg.scale().print("train_summary");
    let val = evaluate(
        &model,
        val_tokens,
        batch,
        block_len,
        val_steps,
        steps,
        val_mode.data_offset(steps, val_fixed_offset),
        &train_config,
        config.d_r,
    );
    if update_best_val(&mut best_val, steps, &val) {
        best_model = Some((steps, val.clone(), model.clone()));
    }
    val.print("val_summary");
    if let Some((best_step, best)) = best_val.as_ref() {
        best.print_at_step("best_val_summary", *best_step);
    }
    if let Some((best_step, _, best_model)) = best_model.as_ref() {
        let best_frozen = evaluate_frozen_fpm_ablation(
            best_model,
            val_tokens,
            batch,
            block_len,
            val_steps,
            *best_step,
            val_mode.data_offset(*best_step, val_fixed_offset),
            &train_config,
            config.d_r,
        );
        best_frozen.print("best_frozen_fpm_ablation_summary");
    }
    let final_frozen = evaluate_frozen_fpm_ablation(
        &model,
        val_tokens,
        batch,
        block_len,
        val_steps,
        steps,
        val_mode.data_offset(steps, val_fixed_offset),
        &train_config,
        config.d_r,
    );
    final_frozen.print("final_frozen_fpm_ablation_summary");
}

fn update_best_val(
    best: &mut Option<(usize, MetricAverages)>,
    step: usize,
    val: &MetricAverages,
) -> bool {
    let is_better = best
        .as_ref()
        .map(|(_, current)| val.loss_post < current.loss_post)
        .unwrap_or(true);
    if is_better {
        *best = Some((step, val.clone()));
    }
    is_better
}

fn make_train_config(slot_count: usize, steps: usize) -> BlockTrainConfig {
    let field_mode = DeqFieldMode::Slots;
    let mut train = BlockTrainConfig::experimental_for_field_mode(field_mode);
    train.slot_count = slot_count;
    train.projection_rank = env_usize("AIDEEN_BLOCK_DEQ_PROJ_RANK", 32);
    train.mixer_mode = DeqMixerMode::DepthwiseConv;
    train.fpm_mode = FpmMode::OperatorLowRank;
    train.use_memory = env_bool("AIDEEN_BLOCK_DEQ_MEMORY", true);
    train.use_fpm_memory = env_bool("AIDEEN_BLOCK_DEQ_FPM", true);
    train.value_mode = FastValueMode::TokenZDeltaHSlotSummary;
    train.fpm_target_mode = env::var("AIDEEN_BLOCK_DEQ_FPM_TARGET")
        .ok()
        .map(|v| FpmTargetMode::parse(&v))
        .unwrap_or(FpmTargetMode::UtilityAlignedDelta);
    train.fpm_conditioning_mode = FpmConditioningMode::QueryTokenBlend;
    train.fpm_target_scale_mode = FpmTargetScaleMode::TokenState;
    train.pre_deq_input_context_mode = PreDeqInputContextMode::ResidualLearnedRelationEntity;
    train.fpm_retrieval_quality_mode = FpmRetrievalQualityMode::Linear;
    train.consolidate_fpm = env_bool("AIDEEN_BLOCK_DEQ_CONSOLIDATE_FPM", train.use_fpm_memory);
    train.train_decoder = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_DECODER", true);
    train.train_embedding = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_EMBED", true);
    train.train_deq_transition = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_DEQ", true);
    train.train_state_update = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_STATE", true);
    train.train_memory_projection = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_MEMORY_PROJ", true);
    train.train_slot_router = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_ROUTER", true);
    train.train_cross_read = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_CROSS_READ", true);
    train.train_fpm_operator = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_FPM_OPERATOR", true);
    train.train_pre_deq_context = env_bool("AIDEEN_BLOCK_DEQ_TRAIN_PRE_DEQ_CONTEXT", true);
    train.decoder_lr = env_f32("AIDEEN_BLOCK_DEQ_DECODER_LR", 0.25);
    train.embed_lr = env_f32("AIDEEN_BLOCK_DEQ_EMBED_LR", 0.05);
    train.deq_lr = env_f32("AIDEEN_BLOCK_DEQ_DEQ_LR", 0.01);
    train.state_lr = env_f32("AIDEEN_BLOCK_DEQ_STATE_LR", 0.05);
    train.memory_projection_lr = env_f32("AIDEEN_BLOCK_DEQ_MEMORY_PROJ_LR", 0.01);
    train.router_lr = env_f32("AIDEEN_BLOCK_DEQ_ROUTER_LR", 0.01);
    train.cross_read_lr = env_f32("AIDEEN_BLOCK_DEQ_CROSS_READ_LR", 0.01);
    train.fpm_operator_lr = env_f32("AIDEEN_BLOCK_DEQ_FPM_OPERATOR_LR", 0.01);
    train.pre_deq_context_lr = env_f32("AIDEEN_BLOCK_DEQ_PRE_DEQ_CONTEXT_LR", 0.05);
    train.fpm_min_stability = env_f32("AIDEEN_BLOCK_DEQ_FPM_MIN_STABILITY", 0.35);
    train.fpm_cond_total_steps = env_usize("AIDEEN_BLOCK_DEQ_FPM_COND_TOTAL_STEPS", steps);
    train.fpm_sim_high = env_f32("AIDEEN_BLOCK_DEQ_FPM_SIM_HIGH", 0.75);
    train.fpm_gate_min_bandwidth = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_MIN_BANDWIDTH", 0.0);
    train.fpm_trainable_gate = env_bool("AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE", true);
    train.fpm_gate_lr = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_LR", 0.01);
    train.fpm_gate_gain = env_f32("AIDEEN_BLOCK_DEQ_FPM_GATE_GAIN", 100.0);
    train.fpm_functional_gain_scale = env_f32("AIDEEN_BLOCK_DEQ_FPM_FUNCTIONAL_GAIN_SCALE", 0.02);
    train.fpm_functional_bootstrap_steps =
        env_usize("AIDEEN_BLOCK_DEQ_FPM_FUNCTIONAL_BOOTSTRAP_STEPS", 1000);
    train.fpm_functional_mix = env_f32("AIDEEN_BLOCK_DEQ_FPM_FUNCTIONAL_MIX", 0.25);
    train.fpm_gate_reward_mode = env::var("AIDEEN_BLOCK_DEQ_FPM_GATE_REWARD_MODE")
        .ok()
        .map(|v| FpmGateRewardMode::from_str(&v))
        .unwrap_or(FpmGateRewardMode::RetrievalAdvantage);
    train
}

fn evaluate(
    model: &BlockDeqModel,
    tokens: &[u32],
    batch: usize,
    block_len: usize,
    steps: usize,
    checkpoint_step: usize,
    data_offset: usize,
    train_config: &BlockTrainConfig,
    d_r: usize,
) -> MetricAverages {
    let mut eval_model = model.clone();
    let mut eval_config = train_config.clone();
    eval_config.train_decoder = false;
    eval_config.train_embedding = false;
    eval_config.train_deq_transition = false;
    eval_config.train_state_update = false;
    eval_config.train_memory_projection = false;
    eval_config.train_slot_router = false;
    eval_config.train_cross_read = false;
    eval_config.train_fpm_operator = false;
    eval_config.train_pre_deq_context = false;
    eval_config.fpm_trainable_gate = false;

    let mut h_curr = Tensor2::zeros(batch, d_r);
    let mut avg = MetricAverages::default();
    for i in 0..steps.max(1) {
        let (inputs, targets) = make_next_token_batch(tokens, batch, block_len, data_offset + i, 0);
        let out = eval_model.train_block_step_with_targets(
            &inputs,
            &targets,
            batch,
            block_len,
            &h_curr,
            checkpoint_step + i,
            &eval_config,
        );
        h_curr = out.h_curr;
        avg.add(&out.metrics);
    }
    avg.scale()
}

fn evaluate_frozen_fpm_ablation(
    model: &BlockDeqModel,
    tokens: &[u32],
    batch: usize,
    block_len: usize,
    steps: usize,
    checkpoint_step: usize,
    data_offset: usize,
    train_config: &BlockTrainConfig,
    d_r: usize,
) -> FrozenFpmAblationAverages {
    let mut on_model = model.clone();
    let mut off_model = model.clone();
    let mut h_on = Tensor2::zeros(batch, d_r);
    let mut h_off = Tensor2::zeros(batch, d_r);
    let mut avg = FrozenFpmAblationAverages::default();
    for i in 0..steps.max(1) {
        let (inputs, targets) = make_next_token_batch(tokens, batch, block_len, data_offset + i, 0);
        let out_on = on_model.forward_block_with_train_config(
            &inputs,
            batch,
            block_len,
            &h_on,
            checkpoint_step + i,
            train_config,
            true,
        );
        let out_off = off_model.forward_block_with_train_config(
            &inputs,
            batch,
            block_len,
            &h_off,
            checkpoint_step + i,
            train_config,
            false,
        );
        let loss_on = block_cross_entropy_loss(&out_on.logits, &targets);
        let loss_off = block_cross_entropy_loss(&out_off.logits, &targets);
        avg.add(loss_on, loss_off, &out_on);
        h_on = out_on.h_curr;
        h_off = out_off.h_curr;
    }
    avg.scale()
}

fn make_next_token_batch(
    tokens: &[u32],
    batch: usize,
    block_len: usize,
    step: usize,
    sample_offset: usize,
) -> (Vec<u32>, Vec<u32>) {
    let len = tokens.len().max(1);
    let mut inputs = vec![0u32; batch * block_len];
    let mut targets = vec![0u32; batch * block_len];
    for b in 0..batch {
        let start = (sample_offset + step * batch * block_len + b * block_len) % len;
        for k in 0..block_len {
            let idx = (start + k) % len;
            inputs[b * block_len + k] = tokens[idx];
            targets[b * block_len + k] = tokens[(idx + 1) % len];
        }
    }
    (inputs, targets)
}

fn encode_corpus(
    corpus: &str,
    mode: TokenMode,
    tokenizer_file: Option<&str>,
    requested_vocab: usize,
) -> (Vec<u32>, usize, String) {
    match mode {
        TokenMode::Byte => {
            let tokens: Vec<u32> = corpus.bytes().map(|b| b as u32).collect();
            (tokens, 256, "byte".to_string())
        }
        TokenMode::ByteMod => {
            let vocab = requested_vocab.max(1);
            let tokens: Vec<u32> = corpus
                .bytes()
                .map(|b| (b as usize % vocab) as u32)
                .collect();
            (tokens, vocab, format!("byte_mod({})", vocab))
        }
        TokenMode::Char => {
            let tok = Tokenizer::from_text(corpus, ArchitectureConfig::default());
            let tokens = tok.encode(corpus);
            (tokens, tok.vocab_size(), "char".to_string())
        }
        TokenMode::Bpe => {
            let path = tokenizer_file.unwrap_or_else(|| {
                panic!("AIDEEN_BLOCK_DEQ_TOKENIZER=bpe requires AIDEEN_BLOCK_DEQ_TOKENIZER_FILE")
            });
            let tok = Tokenizer::from_file(path, ArchitectureConfig::default())
                .unwrap_or_else(|err| panic!("failed to load tokenizer {}: {}", path, err));
            let tokens = tok.encode(corpus);
            (tokens, tok.vocab_size(), format!("bpe({})", path))
        }
    }
}

fn parse_token_mode(raw: &str) -> TokenMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "byte" | "bytes" => TokenMode::Byte,
        "byte_mod" | "bytes_mod" | "mod" => TokenMode::ByteMod,
        "bpe" | "hf" | "tokenizers" => TokenMode::Bpe,
        "char" | "chars" | "character" => TokenMode::Char,
        other => panic!("unknown AIDEEN_BLOCK_DEQ_TOKENIZER={}", other),
    }
}

fn env_string(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_string())
}

fn env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(default)
}

fn env_bool(name: &str, default: bool) -> bool {
    env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(default)
}

#[allow(dead_code)]
fn eval_loss_only(
    model: &mut BlockDeqModel,
    inputs: &[u32],
    targets: &[u32],
    batch: usize,
    block_len: usize,
    h_prev: &Tensor2,
) -> f32 {
    let out = model.forward_block_with_options(inputs, batch, block_len, h_prev, true, false);
    block_cross_entropy_loss(&out.logits, targets)
}
