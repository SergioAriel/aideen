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
    pub coverage: f32,
    pub load_balance_std: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PreDeqEntityDiagnostics {
    pub entropy: f32,
    pub utilization_std: f32,
    pub collapse_ratio: f32,
    pub top1_confidence: f32,
    pub readback_cosine: f32,
    pub delta_rms: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RetrievalStats {
    pub mean_similarity: f32,
    pub mean_conditioning_rms: f32,
    pub mean_raw_delta_rms: f32,
    pub mean_post_delta_rms: f32,
}

#[derive(Clone, Copy, Debug)]
struct RetrievalControl {
    top_k: usize,
    min_cosine: f32,
    weight_power: f32,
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
    pub block_summary: Tensor2,
    pub memory_value_summary: Tensor2,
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
    pub fpm_conditioning_rms: f32,
    pub fpm_raw_delta_rms: f32,
    pub fpm_post_delta_rms: f32,
    pub memory_rms: f32,
    pub fpm_gated_rms: f32,
    pub fpm_memory_component_rms: f32,
    pub pre_deq_input_rms: f32,
    pub pre_deq_input_cosine: f32,
    pub pre_deq_input_shift_rms: f32,
    pub pre_deq_entity_diagnostics: PreDeqEntityDiagnostics,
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
    TokenZDeltaH,
    TokenZDeltaHSlotSummary,
    TokenZDeltaHSlotSummaryDeltaZ,
}

impl FastValueMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "z" | "z_star" => Self::Z,
            "delta" | "delta_h" | "dh" => Self::DeltaH,
            "z_delta" | "zdh" => Self::ZDelta,
            "token_z_delta_h" | "tz_dh" | "tokenz_dh" => Self::TokenZDeltaH,
            "token_z_delta_h_slot_summary" | "tz_dh_ss" | "tokenz_dh_ss" => {
                Self::TokenZDeltaHSlotSummary
            }
            "token_z_delta_h_slot_summary_delta_z" | "tz_dh_ss_dz" | "tokenz_dh_ss_dz" => {
                Self::TokenZDeltaHSlotSummaryDeltaZ
            }
            _ => Self::ZDeltaError,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Z => "z",
            Self::DeltaH => "delta_h",
            Self::ZDelta => "z_delta",
            Self::ZDeltaError => "z_delta_error",
            Self::TokenZDeltaH => "token_z_delta_h",
            Self::TokenZDeltaHSlotSummary => "token_z_delta_h_slot_summary",
            Self::TokenZDeltaHSlotSummaryDeltaZ => "token_z_delta_h_slot_summary_delta_z",
        }
    }
}

/// Target mode for slow Persistent Memory (FPM).
///
/// NOTE ON ARCHITECTURAL CONTRACT:
/// FPM (Fixed-Point Memory) does NOT mean literal z* (fixed-point state) memory insertion.
/// Instead, the latent prototype bank stores stable, fixed-point-derived transition operators
/// that assist step-wise trajectory contractivity.
/// - The default experimental target is `SmoothedDeltaH` = 0.85 * (h_curr - h_prev).
/// - `ScaledDeltaH` keeps the semantic direction of delta_h but expresses it in the
///   operator conditioning scale, so it can test target/conditioning contract alignment.
/// - Storing raw token states (z*) or slot summaries absolute values is kept strictly as off-by-default debug modes
///   as they introduce massive representation scaling pressure that regresses perplexity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpmTargetMode {
    FastValue,
    DeltaH,
    SlotSummary,
    SlotSummaryDeltaH,
    SmoothedDeltaH,
    ScaledDeltaH,
    UtilityAlignedDelta,
    FunctionalResidual,
    UtilityFunctionalMix,
    HybridPhysical,
}

impl FpmTargetMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "fast" | "fast_value" => Self::FastValue,
            "delta" | "delta_h" | "dh" => Self::DeltaH,
            "summary" | "slot_summary" | "ss" => Self::SlotSummary,
            "summary_delta" | "summary_delta_h" | "ss_dh" => Self::SlotSummaryDeltaH,
            "smoothed" | "smoothed_delta_h" | "sdh" => Self::SmoothedDeltaH,
            "scaled" | "scaled_delta_h" | "scale_delta_h" | "scdh" => Self::ScaledDeltaH,
            "utility" | "utility_aligned" | "utility_aligned_delta" | "uad" => {
                Self::UtilityAlignedDelta
            }
            "functional_residual" | "functional" | "residual_fpm" => Self::FunctionalResidual,
            "utility_functional_mix" | "functional_mix" | "utility_functional" | "ufm" => {
                Self::UtilityFunctionalMix
            }
            "hybrid" | "hybrid_physical" | "hp" => Self::HybridPhysical,
            _ => Self::DeltaH, // DeltaH is now default
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FastValue => "fast_value",
            Self::DeltaH => "delta_h",
            Self::SlotSummary => "slot_summary",
            Self::SlotSummaryDeltaH => "slot_summary_delta_h",
            Self::SmoothedDeltaH => "smoothed_delta_h",
            Self::ScaledDeltaH => "scaled_delta_h",
            Self::UtilityAlignedDelta => "utility_aligned_delta",
            Self::FunctionalResidual => "functional_residual",
            Self::UtilityFunctionalMix => "utility_functional_mix",
            Self::HybridPhysical => "hybrid_physical",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpmConditioningMode {
    TokenState,
    NormalizedTokenState,
    QueryState,
    QueryTokenBlend,
}

impl FpmConditioningMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "normalized_token"
            | "normalized_token_state"
            | "norm_token"
            | "norm_token_state"
            | "write_condition_like" => Self::NormalizedTokenState,
            "query" | "query_state" => Self::QueryState,
            "blend" | "query_token_blend" | "qt_blend" => Self::QueryTokenBlend,
            _ => Self::TokenState,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TokenState => "token_state",
            Self::NormalizedTokenState => "normalized_token_state",
            Self::QueryState => "query_state",
            Self::QueryTokenBlend => "query_token_blend",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpmTargetScaleMode {
    ReadCondition,
    TokenState,
}

impl FpmTargetScaleMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "token" | "token_state" | "unnormalized_token" | "legacy_token" => Self::TokenState,
            _ => Self::ReadCondition,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ReadCondition => "read_condition",
            Self::TokenState => "token_state",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreDeqInputContextMode {
    Raw,
    ResidualEntity,
    ResidualCompetitiveEntity,
    ResidualRelationEntity,
    ResidualLearnedRelationEntity,
}

impl PreDeqInputContextMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "entity" | "entity_residual" | "residual_entity" | "pre_deq_entity" => {
                Self::ResidualEntity
            }
            "competitive_entity"
            | "entity_competitive"
            | "residual_competitive_entity"
            | "residual_entity_competitive"
            | "pre_deq_competitive_entity" => Self::ResidualCompetitiveEntity,
            "relation_entity"
            | "entity_relation"
            | "residual_relation_entity"
            | "residual_entity_relation"
            | "pre_deq_relation_entity" => Self::ResidualRelationEntity,
            "learned_relation_entity"
            | "relation_entity_learned"
            | "residual_learned_relation_entity"
            | "residual_relation_entity_learned"
            | "pre_deq_learned_relation_entity" => Self::ResidualLearnedRelationEntity,
            _ => Self::Raw,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::ResidualEntity => "residual_entity",
            Self::ResidualCompetitiveEntity => "residual_competitive_entity",
            Self::ResidualRelationEntity => "residual_relation_entity",
            Self::ResidualLearnedRelationEntity => "residual_learned_relation_entity",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpmRetrievalQualityMode {
    Linear,
    Sqrt,
}

impl FpmRetrievalQualityMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "sqrt" | "root" | "sqrt_quality" => Self::Sqrt,
            _ => Self::Linear,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Sqrt => "sqrt",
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
    pub train_pre_deq_context: bool,
    pub decoder_lr: f32,
    pub embed_lr: f32,
    pub deq_lr: f32,
    pub state_lr: f32,
    pub memory_projection_lr: f32,
    pub router_lr: f32,
    pub cross_read_lr: f32,
    pub fpm_operator_lr: f32,
    pub pre_deq_context_lr: f32,
    pub gate_lr: f32,
    pub memory_warmup_writes: usize,
    pub memory_write_min_utility: f32,
    pub fpm_feed_min_score: f32,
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
    pub fpm_target_mode: FpmTargetMode,
    pub fpm_conditioning_mode: FpmConditioningMode,
    pub fpm_target_scale_mode: FpmTargetScaleMode,
    pub pre_deq_input_context_mode: PreDeqInputContextMode,
    pub fpm_retrieval_quality_mode: FpmRetrievalQualityMode,
    pub consolidate_fpm: bool,
    pub fpm_conditional_gate: bool,
    pub fpm_sim_low: f32,
    pub fpm_sim_high: f32,
    pub fpm_interf_max: f32,
    pub fpm_cond_total_steps: usize,
    pub fpm_gate_floor: f32,
    pub fpm_gate_min_bandwidth: f32,
    pub fpm_gate_prior: f32,
    pub fpm_gate_logit_offset: f32,
    // Phase 6A: trainable residual gate
    pub fpm_trainable_gate: bool,
    pub fpm_gate_lr: f32,
    // Phase 6D: reward calibration mode
    pub fpm_gate_reward_mode: FpmGateRewardMode,
    // Phase 6D-bis: gradient gain to compensate for small policy_reward magnitude
    // (default 100.0: scales g_m so that updates are effective even when fpm_utility ~1e-3)
    pub fpm_gate_gain: f32,
    pub fpm_functional_gain_scale: f32,
    pub fpm_functional_bootstrap_steps: usize,
    pub fpm_functional_mix: f32,
    // Phase 7A: optional marginal admission over the existing FPM feed/prototype set.
    pub fpm_marginal_admission: bool,
    pub fpm_marginal_conflict_penalty: f32,
    pub fpm_marginal_redundancy_penalty: f32,
    pub fpm_marginal_novelty_bonus: f32,
    pub fpm_batch_weighting: bool,
    pub fpm_batch_damping: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FpmGateRewardMode {
    /// A: reward = fpm_utility (pure directional signal)
    UtilityOnly,
    /// B: reward = fpm_utility / (fast_retrieval_loss + fpm_retrieval_loss + 1e-6)
    Normalized,
    /// C: reward = fpm_utility - running_mean_fpm_utility (relative to own baseline)
    RelativeToBaseline,
    /// D: reward = fpm_utility - conditional_baseline (conditional advantage)
    ConditionalAdvantage,
    /// E: conditional advantage with harm-balanced negative updates to prevent global opening.
    ConditionalBalanced,
    /// F: reward follows retrieval advantage, not only local CE ablation utility.
    RetrievalAdvantage,
    /// Original (Phase 6C): reward = fpm_utility - fast_retrieval_loss
    Original,
}

impl FpmGateRewardMode {
    pub fn from_str(s: &str) -> Self {
        let normalized: String = s
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match normalized.as_str() {
            "utility_only" | "a" => Self::UtilityOnly,
            "utilityonly" => Self::UtilityOnly,
            "normalized" | "b" => Self::Normalized,
            "relative" | "relativetobaseline" | "c" => Self::RelativeToBaseline,
            "conditional" | "conditionaladvantage" | "advantage" | "d" => {
                Self::ConditionalAdvantage
            }
            "balanced" | "conditionalbalanced" | "balancedadvantage" | "e" => {
                Self::ConditionalBalanced
            }
            "retrievaladvantage" | "retrieval" | "retrievalquality" | "f" => {
                Self::RetrievalAdvantage
            }
            _ => Self::Original,
        }
    }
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
            train_pre_deq_context: false,
            decoder_lr: 0.25,
            embed_lr: 0.05,
            deq_lr: 0.01,
            state_lr: 0.05,
            memory_projection_lr: 0.01,
            router_lr: 0.01,
            cross_read_lr: 0.01,
            fpm_operator_lr: 0.01,
            pre_deq_context_lr: 0.05,
            gate_lr: 0.2,
            memory_warmup_writes: 1,
            memory_write_min_utility: 0.0,
            fpm_feed_min_score: 0.25,
            memory_retrieval_top_k: 1,
            memory_retrieval_min_cosine: 0.0,
            memory_loss_weight_projection: 1.0,
            memory_loss_weight_retrieval: 1.0,
            memory_loss_weight_fused: 1.0,
            fpm_min_usage: 1.0,
            fpm_min_utility: 1.0e-6,
            fpm_min_stability: 0.35,
            fpm_consolidate_every: 2,
            value_mode: FastValueMode::DeltaH,
            fpm_target_mode: FpmTargetMode::SmoothedDeltaH, // Default target is SmoothedDeltaH
            fpm_conditioning_mode: FpmConditioningMode::TokenState,
            fpm_target_scale_mode: FpmTargetScaleMode::ReadCondition,
            pre_deq_input_context_mode: PreDeqInputContextMode::Raw,
            fpm_retrieval_quality_mode: FpmRetrievalQualityMode::Linear,
            consolidate_fpm: false,
            fpm_conditional_gate: false,
            fpm_sim_low: 0.50,
            fpm_sim_high: 0.80,
            fpm_interf_max: 0.15,
            fpm_cond_total_steps: 32,
            fpm_gate_floor: 0.0,
            fpm_gate_min_bandwidth: 0.0,
            fpm_gate_prior: 0.0,
            fpm_gate_logit_offset: 0.0,
            fpm_trainable_gate: false,
            fpm_gate_lr: 0.01,
            fpm_gate_reward_mode: FpmGateRewardMode::Original,
            fpm_gate_gain: 100.0,
            fpm_functional_gain_scale: 0.02,
            fpm_functional_bootstrap_steps: 0,
            fpm_functional_mix: 0.25,
            fpm_marginal_admission: false,
            fpm_marginal_conflict_penalty: 0.5,
            fpm_marginal_redundancy_penalty: 0.25,
            fpm_marginal_novelty_bonus: 0.10,
            fpm_batch_weighting: false,
            fpm_batch_damping: false,
        }
    }
}

impl BlockTrainConfig {
    pub fn experimental_for_field_mode(field_mode: DeqFieldMode) -> Self {
        let mut config = Self {
            field_mode,
            ..Self::default()
        };
        if matches!(field_mode, DeqFieldMode::Slots) {
            config.slot_count = 4;
            config.value_mode = FastValueMode::TokenZDeltaHSlotSummary;
            config.fpm_target_mode = FpmTargetMode::SmoothedDeltaH; // Default experimental mode
            config.fpm_conditioning_mode = FpmConditioningMode::QueryState;
            config.fpm_target_scale_mode = FpmTargetScaleMode::ReadCondition;
            config.pre_deq_input_context_mode = PreDeqInputContextMode::Raw;
            config.fpm_retrieval_quality_mode = FpmRetrievalQualityMode::Linear;
        }
        config
    }
}

#[derive(Clone, Debug)]
pub struct BlockTrainMetrics {
    pub loss_pre: f32,
    pub loss_train: f32,
    pub loss_post: f32,
    pub memory_utility: f32,
    pub fast_utility: f32,
    pub fpm_utility: f32,
    pub memory_write_score: f32,
    pub fpm_write_score: f32,
    pub memory_written: bool,
    pub fast_entries: usize,
    pub fpm_feed_entries: usize,
    pub fpm_prototypes: usize,
    pub fast_usage_mean: f32,
    pub fast_utility_mean: f32,
    pub fast_merge_rate: f32,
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
    pub slot_coverage: f32,
    pub slot_load_balance_std: f32,
    pub cross_read_sharpness: f32,
    pub value_mix_weights: Vec<f32>,
    pub fpm_projected_count: usize,
    pub fpm_feed_count: usize,
    pub fpm_candidate_count: usize,
    pub fpm_consolidated_count: usize,
    pub fpm_candidate_accept_rate: f32,
    pub fast_write_score_mean: f32,
    pub fast_write_score_max: f32,
    pub fpm_feed_score_mean: f32,
    pub fpm_feed_score_max: f32,
    pub fpm_marginal_score_mean: f32,
    pub fpm_candidate_conflict_mean: f32,
    pub fpm_candidate_novelty_mean: f32,
    pub fpm_candidate_redundancy_mean: f32,
    pub fpm_marginal_accept_rate: f32,
    pub fpm_consolidation_accept_rate: f32,
    pub fpm_replay_utility: f32,
    pub fpm_target_rms: f32,
    pub fpm_conditioning_rms: f32,
    pub fpm_handoff_key_rms: f32,
    pub fpm_handoff_value_rms: f32,
    pub fpm_handoff_condition_rms: f32,
    pub fpm_handoff_read_condition_rms: f32,
    pub fpm_handoff_x_key_cosine: f32,
    pub fpm_handoff_x_value_cosine: f32,
    pub fpm_handoff_x_condition_cosine: f32,
    pub fpm_handoff_x_read_condition_cosine: f32,
    pub fpm_handoff_x_target_cosine: f32,
    pub fpm_handoff_key_condition_cosine: f32,
    pub fpm_handoff_write_read_condition_cosine: f32,
    pub fpm_handoff_value_target_cosine: f32,
    pub fpm_handoff_condition_target_cosine: f32,
    pub fpm_handoff_read_condition_target_cosine: f32,
    pub fpm_raw_operator_delta_rms: f32,
    pub fpm_operator_delta_rms: f32,
    pub memory_rms: f32,
    pub fpm_gated_rms: f32,
    pub fpm_memory_component_rms: f32,
    pub fpm_gated_to_retrieved_ratio: f32,
    pub fpm_component_to_memory_ratio: f32,
    pub fpm_operator_target_cosine: f32,
    pub fpm_operator_norm_mse: f32,
    pub fpm_useful_high_mse: f32,
    pub fpm_functional_loss_gain: f32,
    pub fpm_functional_usefulness: f32,
    pub fpm_functional_residual_rms: f32,
    pub fpm_functional_target_rms: f32,
    pub fpm_functional_target_cosine: f32,
    pub fpm_functional_bootstrap_active: f32,
    pub pre_deq_input_rms: f32,
    pub pre_deq_input_cosine: f32,
    pub pre_deq_input_shift_rms: f32,
    pub pre_deq_alpha_entity: f32,
    pub pre_deq_rel_w_x: f32,
    pub pre_deq_rel_w_prev: f32,
    pub pre_deq_rel_w_next: f32,
    pub pre_deq_rel_w_block: f32,
    pub pre_deq_entity_entropy: f32,
    pub pre_deq_entity_utilization_std: f32,
    pub pre_deq_entity_collapse_ratio: f32,
    pub pre_deq_entity_top1_confidence: f32,
    pub pre_deq_entity_readback_cosine: f32,
    pub pre_deq_entity_delta_rms: f32,
    pub pre_deq_context_train_loss: f32,
    pub fpm_interference_score: f32,
    pub fpm_interference_before: f32,
    pub fpm_interference_after: f32,
    pub fpm_group_count: usize,
    pub fpm_group_size_mean: f32,
    pub fpm_group_value_cosine_mean: f32,
    pub fpm_group_quality_mean: f32,
    pub fpm_group_lr_scale_mean: f32,
    pub fpm_group_lr_mean: f32,
    pub fpm_group_lr_damp_mean: f32,
    pub fpm_group_damped_lr_mean: f32,
    // Phase 6A: residual gate diagnostics
    pub fpm_gate_heuristic_m: f32,
    pub fpm_gate_learned_delta: f32,
    pub fpm_gate_multiplier: f32,
    pub fpm_gate_base_cap: f32,
    pub fpm_gate_cap: f32,
    pub fpm_gate_desired_mean: f32,
    // Phase 6D: reward diagnostics
    pub fpm_gate_policy_reward: f32,
    pub fpm_gate_g_m: f32,
    pub fpm_gate_g_u: f32,
    pub fpm_gate_lambda: f32,
    // Phase 6E: conditional advantage baseline
    pub fpm_gate_cond_baseline: f32,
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
        let mut out = self.forward_vec_no_bias(input);
        for (out_o, bias_o) in out.iter_mut().zip(self.bias.iter()) {
            *out_o += bias_o;
        }
        out
    }

    pub fn forward_vec_no_bias(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.in_dim);
        let mut hidden = vec![0.0; self.rank];
        for (i, &x) in input.iter().enumerate() {
            for (r, hidden_r) in hidden.iter_mut().enumerate().take(self.rank) {
                *hidden_r += x * self.w_up[i * self.rank + r];
            }
        }
        let mut out = vec![0.0; self.out_dim];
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
    wv_slot_summary: LowRankLinear,
    mix_z_delta: [f32; 2],
    mix_z_delta_error: [f32; 3],
    mix_token_z_delta_h: [f32; 2],
    mix_token_z_delta_h_slot_summary: [f32; 3],
    mix_token_z_delta_h_slot_summary_delta_z: [f32; 4],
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
            wv_slot_summary: LowRankLinear::new(d_model, d_model, rank, 0.9),
            mix_z_delta: softmax2_logits([0.55, 0.45]),
            mix_z_delta_error: softmax3_logits([0.45, 0.35, 0.20]),
            mix_token_z_delta_h: softmax2_logits([0.50, 0.50]),
            mix_token_z_delta_h_slot_summary: softmax3_logits([0.50, 0.30, 0.20]),
            mix_token_z_delta_h_slot_summary_delta_z: softmax4_logits([0.45, 0.25, 0.20, 0.10]),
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
        slot_summary: &Tensor2,
        value_mode: FastValueMode,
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
            let slot_summary_row = slot_summary.row(bi);
            let summary_proj = self.wv_slot_summary.forward_vec(&slot_summary_row);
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
                let z_proj = self.wv_z.forward_vec(&z_row);
                let dz_proj = self.wv_delta_z.forward_vec(&delta_z);
                let v = self.compose_projected_value(
                    value_mode,
                    &z_proj,
                    &dh_proj,
                    &summary_proj,
                    &dz_proj,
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
        slot_summary: &Tensor2,
        value_mode: FastValueMode,
    ) -> f32 {
        let projected = self.project_entries(x, h_prev, z_star, h_curr, slot_summary, value_mode);
        let mut ss = 0.0;
        let mut n = 0usize;
        for bi in 0..x.b {
            let hp = h_prev.row(bi);
            let hc = h_curr.row(bi);
            let expected_delta_h = vector_sub(&hc, &hp);
            let slot_summary_row = slot_summary.row(bi);
            for ti in 0..x.k {
                let entry = bi * x.k + ti;
                let x_row = x.row(bi, ti);
                let z_row = z_star.row(bi, ti);
                let delta_z = vector_sub(&z_row, &x_row);
                let expected = compose_raw_value_target(
                    value_mode,
                    &z_row,
                    &expected_delta_h,
                    &slot_summary_row,
                    &delta_z,
                );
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
        slot_summary: &Tensor2,
        value_mode: FastValueMode,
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
        let mut v_summary_inputs = Vec::with_capacity(x.b * x.k);
        let mut v_targets = Vec::with_capacity(x.b * x.k);
        for bi in 0..x.b {
            let hp = h_prev.row(bi);
            let hc = h_curr.row(bi);
            let delta_h = vector_sub(&hc, &hp);
            let slot_summary_row = slot_summary.row(bi);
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
                v_z_inputs.push(z_row.clone());
                v_dh_inputs.push(delta_h.clone());
                v_dz_inputs.push(delta_z.clone());
                v_summary_inputs.push(slot_summary_row.clone());
                v_targets.push(compose_raw_value_target(
                    value_mode,
                    &z_row,
                    &delta_h,
                    &slot_summary_row,
                    &delta_z,
                ));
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
                .train_batch_mse(&v_dz_inputs, &v_targets, lr)
            + self
                .wv_slot_summary
                .train_batch_mse(&v_summary_inputs, &v_targets, lr);
        let mix_loss =
            self.train_value_mix_fd(x, h_prev, z_star, h_curr, slot_summary, value_mode, lr);
        (q_loss + k_loss + v_loss + mix_loss) / 10.0
    }

    fn compose_projected_value(
        &self,
        mode: FastValueMode,
        z_proj: &[f32],
        delta_h_proj: &[f32],
        slot_summary_proj: &[f32],
        delta_z_proj: &[f32],
    ) -> Vec<f32> {
        match mode {
            FastValueMode::Z => z_proj.to_vec(),
            FastValueMode::DeltaH => delta_h_proj.to_vec(),
            FastValueMode::ZDelta => weighted_sum2(z_proj, delta_h_proj, self.mix_z_delta),
            FastValueMode::ZDeltaError => {
                weighted_sum3(z_proj, delta_h_proj, delta_z_proj, self.mix_z_delta_error)
            }
            FastValueMode::TokenZDeltaH => {
                weighted_sum2(z_proj, delta_h_proj, self.mix_token_z_delta_h)
            }
            FastValueMode::TokenZDeltaHSlotSummary => weighted_sum3(
                z_proj,
                delta_h_proj,
                slot_summary_proj,
                self.mix_token_z_delta_h_slot_summary,
            ),
            FastValueMode::TokenZDeltaHSlotSummaryDeltaZ => weighted_sum4(
                z_proj,
                delta_h_proj,
                slot_summary_proj,
                delta_z_proj,
                self.mix_token_z_delta_h_slot_summary_delta_z,
            ),
        }
    }

    fn train_value_mix_fd(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        z_star: &Tensor3,
        h_curr: &Tensor2,
        slot_summary: &Tensor2,
        value_mode: FastValueMode,
        lr: f32,
    ) -> f32 {
        let eps = 1.0e-2;
        match value_mode {
            FastValueMode::Z | FastValueMode::DeltaH => {
                self.transition_loss(x, h_prev, z_star, h_curr, slot_summary, value_mode)
            }
            FastValueMode::ZDelta => {
                let grads = finite_diff_mix2(
                    self.mix_z_delta,
                    |weights| {
                        let old = self.mix_z_delta;
                        self.mix_z_delta = weights;
                        let loss = self.transition_loss(
                            x,
                            h_prev,
                            z_star,
                            h_curr,
                            slot_summary,
                            value_mode,
                        );
                        self.mix_z_delta = old;
                        loss
                    },
                    eps,
                );
                for (w, g) in self.mix_z_delta.iter_mut().zip(grads.iter()) {
                    *w = (*w - lr * g).max(1.0e-4);
                }
                self.mix_z_delta = normalize2(self.mix_z_delta);
                self.transition_loss(x, h_prev, z_star, h_curr, slot_summary, value_mode)
            }
            FastValueMode::ZDeltaError => {
                let grads = finite_diff_mix3(
                    self.mix_z_delta_error,
                    |weights| {
                        let old = self.mix_z_delta_error;
                        self.mix_z_delta_error = weights;
                        let loss = self.transition_loss(
                            x,
                            h_prev,
                            z_star,
                            h_curr,
                            slot_summary,
                            value_mode,
                        );
                        self.mix_z_delta_error = old;
                        loss
                    },
                    eps,
                );
                for (w, g) in self.mix_z_delta_error.iter_mut().zip(grads.iter()) {
                    *w = (*w - lr * g).max(1.0e-4);
                }
                self.mix_z_delta_error = normalize3(self.mix_z_delta_error);
                self.transition_loss(x, h_prev, z_star, h_curr, slot_summary, value_mode)
            }
            FastValueMode::TokenZDeltaH => {
                let grads = finite_diff_mix2(
                    self.mix_token_z_delta_h,
                    |weights| {
                        let old = self.mix_token_z_delta_h;
                        self.mix_token_z_delta_h = weights;
                        let loss = self.transition_loss(
                            x,
                            h_prev,
                            z_star,
                            h_curr,
                            slot_summary,
                            value_mode,
                        );
                        self.mix_token_z_delta_h = old;
                        loss
                    },
                    eps,
                );
                for (w, g) in self.mix_token_z_delta_h.iter_mut().zip(grads.iter()) {
                    *w = (*w - lr * g).max(1.0e-4);
                }
                self.mix_token_z_delta_h = normalize2(self.mix_token_z_delta_h);
                self.transition_loss(x, h_prev, z_star, h_curr, slot_summary, value_mode)
            }
            FastValueMode::TokenZDeltaHSlotSummary => {
                let grads = finite_diff_mix3(
                    self.mix_token_z_delta_h_slot_summary,
                    |weights| {
                        let old = self.mix_token_z_delta_h_slot_summary;
                        self.mix_token_z_delta_h_slot_summary = weights;
                        let loss = self.transition_loss(
                            x,
                            h_prev,
                            z_star,
                            h_curr,
                            slot_summary,
                            value_mode,
                        );
                        self.mix_token_z_delta_h_slot_summary = old;
                        loss
                    },
                    eps,
                );
                for (w, g) in self
                    .mix_token_z_delta_h_slot_summary
                    .iter_mut()
                    .zip(grads.iter())
                {
                    *w = (*w - lr * g).max(1.0e-4);
                }
                self.mix_token_z_delta_h_slot_summary =
                    normalize3(self.mix_token_z_delta_h_slot_summary);
                self.transition_loss(x, h_prev, z_star, h_curr, slot_summary, value_mode)
            }
            FastValueMode::TokenZDeltaHSlotSummaryDeltaZ => {
                let grads = finite_diff_mix4(
                    self.mix_token_z_delta_h_slot_summary_delta_z,
                    |weights| {
                        let old = self.mix_token_z_delta_h_slot_summary_delta_z;
                        self.mix_token_z_delta_h_slot_summary_delta_z = weights;
                        let loss = self.transition_loss(
                            x,
                            h_prev,
                            z_star,
                            h_curr,
                            slot_summary,
                            value_mode,
                        );
                        self.mix_token_z_delta_h_slot_summary_delta_z = old;
                        loss
                    },
                    eps,
                );
                for (w, g) in self
                    .mix_token_z_delta_h_slot_summary_delta_z
                    .iter_mut()
                    .zip(grads.iter())
                {
                    *w = (*w - lr * g).max(1.0e-4);
                }
                self.mix_token_z_delta_h_slot_summary_delta_z =
                    normalize4(self.mix_token_z_delta_h_slot_summary_delta_z);
                self.transition_loss(x, h_prev, z_star, h_curr, slot_summary, value_mode)
            }
        }
    }

    fn value_mix_weights(&self, mode: FastValueMode) -> Vec<f32> {
        match mode {
            FastValueMode::Z => vec![1.0],
            FastValueMode::DeltaH => vec![1.0],
            FastValueMode::ZDelta => self.mix_z_delta.to_vec(),
            FastValueMode::ZDeltaError => self.mix_z_delta_error.to_vec(),
            FastValueMode::TokenZDeltaH => self.mix_token_z_delta_h.to_vec(),
            FastValueMode::TokenZDeltaHSlotSummary => {
                self.mix_token_z_delta_h_slot_summary.to_vec()
            }
            FastValueMode::TokenZDeltaHSlotSummaryDeltaZ => {
                self.mix_token_z_delta_h_slot_summary_delta_z.to_vec()
            }
        }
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
    last_projected_writes: usize,
    last_projected_merges: usize,
}

impl FastAssociativeMemory {
    const PROJECTED_MERGE_KEY_SIM: f32 = 0.985;
    const PROJECTED_MERGE_CTX_SIM: f32 = 0.965;
    const PROJECTED_MERGE_VALUE_SIM: f32 = 0.985;
    const PROJECTED_MIN_SCALE_RATIO: f32 = 0.80;

    pub fn new(max_entries: usize, d_model: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            contexts: Vec::new(),
            meta: Vec::new(),
            max_entries,
            d_model,
            last_projected_writes: 0,
            last_projected_merges: 0,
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
        let control = RetrievalControl {
            top_k,
            min_cosine,
            weight_power: 1.0,
        };
        let (out, used, stats) = retrieve_latent_bank_with_indices(
            query,
            &self.keys,
            &self.values,
            self.d_model,
            control,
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
                    FastValueMode::TokenZDeltaH => {
                        vector_add(&vector_scale(&z_row, 0.5), &vector_scale(&delta_h, 0.5))
                    }
                    FastValueMode::TokenZDeltaHSlotSummary => {
                        vector_add(&vector_scale(&z_row, 0.5), &vector_scale(&delta_h, 0.5))
                    }
                    FastValueMode::TokenZDeltaHSlotSummaryDeltaZ => vector_add3(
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
        self.last_projected_writes = keys.len();
        self.last_projected_merges = 0;
        for ((key, value), condition) in keys
            .into_iter()
            .zip(values.into_iter())
            .zip(conditions.into_iter())
        {
            let key = normalized(key);
            let condition = normalized(condition);
            if self.merge_projected_entry_if_compatible(
                &key,
                &value,
                &condition,
                surprise,
                loss_improvement,
                step,
            ) {
                self.last_projected_merges += 1;
                continue;
            }
            self.push_entry(key, value, condition, surprise, loss_improvement, step);
        }
        self.evict_to_capacity(step);
    }

    pub fn write_single_projected_entry(
        &mut self,
        key: Vec<f32>,
        value: Vec<f32>,
        condition: Vec<f32>,
        surprise: f32,
        loss_improvement: f32,
        step: usize,
    ) {
        let key = normalized(key);
        let condition = normalized(condition);
        if self.merge_projected_entry_if_compatible(
            &key,
            &value,
            &condition,
            surprise,
            loss_improvement,
            step,
        ) {
            self.last_projected_merges += 1;
            return;
        }
        self.push_entry(key, value, condition, surprise, loss_improvement, step);
    }

    fn merge_projected_entry_if_compatible(
        &mut self,
        key: &[f32],
        value: &[f32],
        context: &[f32],
        surprise: f32,
        loss_improvement: f32,
        step: usize,
    ) -> bool {
        let Some(idx) = self.find_compatible_projected_entry(key, value, context, loss_improvement)
        else {
            return false;
        };
        self.refresh_projected_entry(idx, key, value, context, surprise, loss_improvement, step);
        true
    }

    fn find_compatible_projected_entry(
        &self,
        key: &[f32],
        value: &[f32],
        context: &[f32],
        loss_improvement: f32,
    ) -> Option<usize> {
        let incoming_value_dir = normalized(value.to_vec());
        let incoming_rms = rms(value);
        self.keys
            .iter()
            .zip(self.values.iter())
            .zip(self.contexts.iter())
            .zip(self.meta.iter())
            .enumerate()
            .filter_map(
                |(idx, (((existing_key, existing_value), existing_ctx), existing_meta))| {
                    let key_sim = cosine(existing_key, key);
                    if key_sim < Self::PROJECTED_MERGE_KEY_SIM {
                        return None;
                    }
                    let ctx_sim = cosine(existing_ctx, context);
                    if ctx_sim < Self::PROJECTED_MERGE_CTX_SIM {
                        return None;
                    }
                    let value_sim =
                        cosine(&normalized(existing_value.clone()), &incoming_value_dir);
                    if value_sim < Self::PROJECTED_MERGE_VALUE_SIM {
                        return None;
                    }
                    let existing_rms = rms(existing_value);
                    let scale_ratio =
                        incoming_rms.min(existing_rms) / incoming_rms.max(existing_rms).max(1.0e-6);
                    if scale_ratio < Self::PROJECTED_MIN_SCALE_RATIO {
                        return None;
                    }
                    let util_compatible =
                        utilities_are_compatible(existing_meta.loss_improvement, loss_improvement);
                    if !util_compatible {
                        return None;
                    }
                    let score =
                        0.40 * key_sim + 0.20 * ctx_sim + 0.30 * value_sim + 0.10 * scale_ratio;
                    Some((idx, score))
                },
            )
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
            .map(|(idx, _)| idx)
    }

    fn refresh_projected_entry(
        &mut self,
        idx: usize,
        key: &[f32],
        value: &[f32],
        context: &[f32],
        surprise: f32,
        loss_improvement: f32,
        step: usize,
    ) {
        let existing_positive = self.meta[idx].loss_improvement.max(0.0);
        let incoming_positive = loss_improvement.max(0.0);
        let existing_weight = 1.0 + existing_positive;
        let incoming_weight = 1.0 + incoming_positive;
        let norm = (existing_weight + incoming_weight).max(1.0e-6);
        let old_w = existing_weight / norm;
        let new_w = incoming_weight / norm;

        self.keys[idx] = normalized(vector_add(
            &vector_scale(&self.keys[idx], old_w),
            &vector_scale(key, new_w),
        ));
        self.values[idx] = vector_add(
            &vector_scale(&self.values[idx], old_w),
            &vector_scale(value, new_w),
        );
        self.contexts[idx] = normalized(vector_add(
            &vector_scale(&self.contexts[idx], old_w),
            &vector_scale(context, new_w),
        ));
        let stability = cosine(&self.keys[idx], &normalized(self.values[idx].clone())).abs();
        let meta = &mut self.meta[idx];
        meta.last_used_step = step;
        meta.usage_count += 1.0;
        meta.surprise = old_w * meta.surprise + new_w * surprise;
        meta.loss_improvement = old_w * meta.loss_improvement + new_w * loss_improvement;
        meta.stability = stability;
        meta.age = 0.0;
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

    pub fn projected_merge_rate(&self) -> f32 {
        if self.last_projected_writes == 0 {
            0.0
        } else {
            self.last_projected_merges as f32 / self.last_projected_writes as f32
        }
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
    last_group_count: usize,
    last_group_size_mean: f32,
    last_group_value_cosine_mean: f32,
    last_group_quality_mean: f32,
    last_group_lr_scale_mean: f32,
    last_group_lr_mean: f32,
    last_group_lr_damp_mean: f32,
    last_group_damped_lr_mean: f32,
}

impl SlowFpmMemory {
    fn prototype_quality(&self, idx: usize) -> f32 {
        let usage = self
            .usage
            .get(idx)
            .copied()
            .map(|u| (u / (u + 8.0)).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let stability = self
            .stability
            .get(idx)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let utility = self
            .utility
            .get(idx)
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
            .clamp(0.0, 1.0);
        (0.40 * stability + 0.35 * usage + 0.25 * utility).clamp(0.05, 1.0)
    }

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
            last_group_count: 0,
            last_group_size_mean: 0.0,
            last_group_value_cosine_mean: 0.0,
            last_group_quality_mean: 0.0,
            last_group_lr_scale_mean: 0.0,
            last_group_lr_mean: 0.0,
            last_group_lr_damp_mean: 0.0,
            last_group_damped_lr_mean: 0.0,
        }
    }

    pub fn retrieve(
        &self,
        query: &Tensor3,
        conditioning: &Tensor3,
        top_k: usize,
        min_cosine: f32,
        mode: FpmMode,
        quality_mode: FpmRetrievalQualityMode,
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
                let mut cond_rms_sum = 0.0;
                let mut raw_delta_rms_sum = 0.0;
                let mut post_delta_rms_sum = 0.0;
                let mut rms_n = 0usize;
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
                        for (idx, sim) in &matches {
                            let quality = self.prototype_quality(*idx);
                            let w = quality * ((*sim - min_cosine.max(0.0)).max(0.0) + 1.0e-3);
                            weights.push(w);
                            weight_sum += w;
                        }
                        let mut mixed = vec![0.0; self.d_model];
                        let cond_rms = rms(&cond);
                        cond_rms_sum += cond_rms;
                        for (((idx, sim), w), slot) in matches.iter().zip(weights.iter()).zip(0..) {
                            let weight = w / weight_sum.max(1.0e-6);
                            let quality = self.prototype_quality(*idx);
                            let mut op_delta = self.operators[*idx].apply_vec(&cond);
                            raw_delta_rms_sum += rms(&op_delta);
                            let max_delta_rms = cond_rms * (0.35 + 0.65 * quality);
                            renorm_vec_rms(&mut op_delta, max_delta_rms.max(1.0e-4));
                            post_delta_rms_sum += rms(&op_delta);
                            rms_n += 1;
                            let contribution_quality = match quality_mode {
                                FpmRetrievalQualityMode::Linear => quality,
                                FpmRetrievalQualityMode::Sqrt => quality.sqrt(),
                            };
                            for di in 0..self.d_model {
                                mixed[di] += weight * contribution_quality * op_delta[di];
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
                        mean_conditioning_rms: cond_rms_sum / sim_n.max(1) as f32,
                        mean_raw_delta_rms: raw_delta_rms_sum / rms_n.max(1) as f32,
                        mean_post_delta_rms: post_delta_rms_sum / rms_n.max(1) as f32,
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
            false,
            false,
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
        use_batch_weighting: bool,
        use_batch_damping: bool,
    ) -> usize {
        let mut count = 0;
        let mut grouped_contexts: Vec<Vec<Vec<f32>>> = vec![Vec::new(); self.max_prototypes];
        let mut grouped_values: Vec<Vec<Vec<f32>>> = vec![Vec::new(); self.max_prototypes];
        let mut grouped_lrs: Vec<f32> = vec![0.0; self.max_prototypes];
        let mut grouped_counts: Vec<usize> = vec![0; self.max_prototypes];
        let mut grouped_quality_sums: Vec<f32> = vec![0.0; self.max_prototypes];
        for (key, value, context, meta) in
            fast.useful_entries(min_usage, min_utility, min_stability)
        {
            let quality = fpm_entry_quality(meta);
            let effective_lr = (lr * (0.5 + quality)).max(1.0e-4);
            if self.proto_keys.len() < self.max_prototypes {
                self.proto_keys.push(key.clone());
                self.proto_values.push(value.clone());
                let op = LowRankOperator::new(
                    self.d_model,
                    self.rank,
                    self.proto_keys.len() as f32 * 0.1,
                );
                self.operators.push(op);
                self.usage
                    .push(meta.usage_count.max(1.0) * quality.max(0.5));
                self.stability.push(meta.stability);
                self.utility.push(meta.loss_improvement);
                let idx = self.proto_keys.len() - 1;
                grouped_contexts[idx].push(context.clone());
                grouped_values[idx].push(value.clone());
                grouped_lrs[idx] += effective_lr;
                grouped_counts[idx] += 1;
                grouped_quality_sums[idx] += quality;
                count += 1;
                continue;
            }
            if let Some((idx, _)) = best_cosine(key, &self.proto_keys) {
                let prior_mass = self.usage[idx].max(1.0);
                let incoming_mass = meta.usage_count.max(1.0) * quality.max(0.25);
                self.usage[idx] += incoming_mass;
                self.utility[idx] = blend_scalar(
                    self.utility[idx],
                    meta.loss_improvement,
                    incoming_mass / self.usage[idx].max(1.0e-6),
                );
                let alpha =
                    (incoming_mass / (prior_mass + incoming_mass).max(1.0e-6)).clamp(0.05, 0.35);
                let old_value = self.proto_values[idx].clone();
                for d in 0..self.d_model {
                    self.proto_keys[idx][d] =
                        (1.0 - alpha) * self.proto_keys[idx][d] + alpha * key[d];
                    self.proto_values[idx][d] =
                        (1.0 - alpha) * self.proto_values[idx][d] + alpha * value[d];
                }
                self.proto_keys[idx] = normalized(std::mem::take(&mut self.proto_keys[idx]));
                self.stability[idx] =
                    0.5 * self.stability[idx] + 0.5 * cosine(value, &old_value).max(0.0);
                if matches!(mode, FpmMode::OperatorLowRank) {
                    grouped_contexts[idx].push(context.clone());
                    grouped_values[idx].push(value.clone());
                    grouped_lrs[idx] += effective_lr;
                    grouped_counts[idx] += 1;
                    grouped_quality_sums[idx] += quality;
                }
                count += 1;
            }
        }
        self.last_group_count = 0;
        self.last_group_size_mean = 0.0;
        self.last_group_value_cosine_mean = 0.0;
        self.last_group_quality_mean = 0.0;
        self.last_group_lr_scale_mean = 0.0;
        self.last_group_lr_mean = 0.0;
        self.last_group_lr_damp_mean = 0.0;
        self.last_group_damped_lr_mean = 0.0;
        if matches!(mode, FpmMode::OperatorLowRank) {
            let mut group_size_sum = 0.0;
            let mut group_value_cos_sum = 0.0;
            let mut group_quality_sum = 0.0;
            let mut group_lr_scale_sum = 0.0;
            let mut group_lr_sum = 0.0;
            let mut group_lr_damp_sum = 0.0;
            let mut group_damped_lr_sum = 0.0;
            for idx in 0..self.operators.len() {
                if grouped_counts[idx] == 0 {
                    continue;
                }
                let batch_lr = grouped_lrs[idx] / grouped_counts[idx] as f32;
                let group_quality = grouped_quality_sums[idx] / grouped_counts[idx] as f32;
                let value_cosine = mean_pairwise_cosine(&grouped_values[idx]);
                let stability_signal = ((value_cosine + 1.0) * 0.5).clamp(0.0, 1.0);
                let size_signal = (grouped_counts[idx] as f32 / (grouped_counts[idx] as f32 + 8.0))
                    .clamp(0.0, 1.0);
                let lr_scale_probe =
                    (0.50 + 0.75 * group_quality + 0.35 * stability_signal + 0.25 * size_signal)
                        .clamp(0.25, 1.75);
                let redundancy_signal = ((value_cosine - 0.65) / 0.35).clamp(0.0, 1.0);
                let damp_probe = (1.0 - 0.35 * redundancy_signal).clamp(0.50, 1.0);
                self.last_group_count += 1;
                group_size_sum += grouped_counts[idx] as f32;
                group_value_cos_sum += value_cosine;
                group_quality_sum += group_quality;
                group_lr_scale_sum += lr_scale_probe;
                group_lr_sum += batch_lr * lr_scale_probe;
                group_lr_damp_sum += damp_probe;
                group_damped_lr_sum += batch_lr * damp_probe;
                let train_lr = if use_batch_damping {
                    batch_lr * damp_probe
                } else if use_batch_weighting {
                    batch_lr * lr_scale_probe.clamp(0.75, 1.50)
                } else {
                    batch_lr
                };
                self.operators[idx].train_pairs(
                    &grouped_contexts[idx],
                    &grouped_values[idx],
                    train_lr,
                );
            }
            let n = self.last_group_count.max(1) as f32;
            self.last_group_size_mean = group_size_sum / n;
            self.last_group_value_cosine_mean = group_value_cos_sum / n;
            self.last_group_quality_mean = group_quality_sum / n;
            self.last_group_lr_scale_mean = group_lr_scale_sum / n;
            self.last_group_lr_mean = group_lr_sum / n;
            self.last_group_lr_damp_mean = group_lr_damp_sum / n;
            self.last_group_damped_lr_mean = group_damped_lr_sum / n;
        }
        count
    }

    pub fn usage_mean(&self) -> f32 {
        mean_by(&self.usage, |x| *x)
    }

    pub fn stability_mean(&self) -> f32 {
        mean_by(&self.stability, |x| *x)
    }

    pub fn last_group_count(&self) -> usize {
        self.last_group_count
    }

    pub fn last_group_size_mean(&self) -> f32 {
        self.last_group_size_mean
    }

    pub fn last_group_value_cosine_mean(&self) -> f32 {
        self.last_group_value_cosine_mean
    }

    pub fn last_group_quality_mean(&self) -> f32 {
        self.last_group_quality_mean
    }

    pub fn last_group_lr_scale_mean(&self) -> f32 {
        self.last_group_lr_scale_mean
    }

    pub fn last_group_lr_mean(&self) -> f32 {
        self.last_group_lr_mean
    }

    pub fn last_group_lr_damp_mean(&self) -> f32 {
        self.last_group_lr_damp_mean
    }

    pub fn last_group_damped_lr_mean(&self) -> f32 {
        self.last_group_damped_lr_mean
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
    pub last_memory_rms: f32,
    pub last_fpm_gated_rms: f32,
    pub last_fpm_memory_component_rms: f32,
    fpm_gate_floor: f32,
    fpm_gate_min_bandwidth: f32,
    fpm_gate_prior: f32,
    fpm_gate_logit_offset: f32,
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
            last_memory_rms: 0.0,
            last_fpm_gated_rms: 0.0,
            last_fpm_memory_component_rms: 0.0,
            fpm_gate_floor: 0.0,
            fpm_gate_min_bandwidth: 0.0,
            fpm_gate_prior: 0.0,
            fpm_gate_logit_offset: 0.0,
        }
    }

    pub fn set_fpm_gate_floor(&mut self, floor: f32) {
        self.fpm_gate_floor = floor.clamp(0.0, 1.0);
    }

    pub fn set_fpm_gate_min_bandwidth(&mut self, bandwidth: f32) {
        self.fpm_gate_min_bandwidth = bandwidth.clamp(0.0, 1.0);
    }

    pub fn set_fpm_gate_prior(&mut self, prior: f32) {
        self.fpm_gate_prior = prior.clamp(0.0, 1.0);
    }

    pub fn set_fpm_gate_logit_offset(&mut self, offset: f32) {
        self.fpm_gate_logit_offset = offset.clamp(-8.0, 8.0);
    }

    pub fn forward(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        r_fast: &Tensor3,
        r_fpm: &Tensor3,
    ) -> Tensor3 {
        self.forward_with_caps(x, h_prev, r_fast, r_fpm, 1.0, 1.0)
    }

    pub fn forward_with_caps(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        r_fast: &Tensor3,
        r_fpm: &Tensor3,
        fast_cap: f32,
        fpm_cap: f32,
    ) -> Tensor3 {
        assert_same_3d(x, r_fast);
        assert_same_3d(x, r_fpm);
        let mut out = Tensor3::zeros(x.b, x.k, x.d);
        let mut fast_sum = 0.0;
        let mut fpm_sum = 0.0;
        let mut memory_ss = 0.0;
        let mut fpm_gated_ss = 0.0;
        let mut fpm_component_ss = 0.0;
        let mut n: f32 = 0.0;
        let zeros = vec![0.0; x.d];
        for bi in 0..x.b {
            let h = h_prev.row(bi);
            for ti in 0..x.k {
                let x_row = x.row(bi, ti);
                let fast_row = r_fast.row(bi, ti);
                let fpm_row = r_fpm.row(bi, ti);
                let fpm_row_active = rms(&fpm_row) > 1.0e-8;
                let fast_logits = self.gate_fast.forward_vec(&concat3(&x_row, &h, &fast_row));
                let fpm_logits = self.gate_fpm.forward_vec(&concat3(&x_row, &h, &fpm_row));
                let mut gated_fast = vec![0.0; x.d];
                let mut gated_fpm = vec![0.0; x.d];
                for di in 0..x.d {
                    let gf = fast_cap.clamp(0.0, 1.0) * sigmoid(fast_logits[di] + self.fast_bias);
                    let raw_gs = fpm_cap.clamp(0.0, 1.0)
                        * sigmoid(fpm_logits[di] + self.fpm_bias + self.fpm_gate_logit_offset);
                    let gs = if fpm_row_active {
                        let prior_gs = self.fpm_gate_prior + (1.0 - self.fpm_gate_prior) * raw_gs;
                        let cap = fpm_cap.clamp(0.0, 1.0);
                        let min_gate = self
                            .fpm_gate_floor
                            .min(cap)
                            .max(self.fpm_gate_min_bandwidth * cap);
                        prior_gs.max(min_gate)
                    } else {
                        raw_gs
                    };
                    gated_fast[di] = gf * fast_row[di];
                    gated_fpm[di] = gs * fpm_row[di];
                    fast_sum += gf;
                    fpm_sum += gs;
                    n += 1.0;
                }
                for value in &gated_fpm {
                    fpm_gated_ss += value * value;
                }
                let fpm_component = self
                    .out_proj
                    .forward_vec_no_bias(&concat2(&zeros, &gated_fpm));
                for value in &fpm_component {
                    fpm_component_ss += value * value;
                }
                let fused = self.out_proj.forward_vec(&concat2(&gated_fast, &gated_fpm));
                for value in &fused {
                    memory_ss += value * value;
                }
                out.write_row(bi, ti, &fused);
            }
        }
        self.last_fast_gate_mean = fast_sum / n.max(1.0);
        self.last_fpm_gate_mean = fpm_sum / n.max(1.0);
        self.last_memory_rms = (memory_ss / n.max(1.0)).sqrt();
        self.last_fpm_gated_rms = (fpm_gated_ss / n.max(1.0)).sqrt();
        self.last_fpm_memory_component_rms = (fpm_component_ss / n.max(1.0)).sqrt();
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
        self.train_toward_target_with_caps(x, h_prev, r_fast, r_fpm, target, lr, 1.0, 1.0)
    }

    pub fn train_toward_target_with_caps(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        r_fast: &Tensor3,
        r_fpm: &Tensor3,
        target: &Tensor3,
        lr: f32,
        fast_cap: f32,
        fpm_cap: f32,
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
                let desired_fast = fast_cap.clamp(0.0, 1.0) * clamp01(fpm_err / sum);
                let desired_fpm = fpm_cap.clamp(0.0, 1.0) * clamp01(fast_err / sum);
                let current_fast = fast_cap.clamp(0.0, 1.0)
                    * sigmoid(self.gate_fast.forward_vec(&feature_fast)[0] + self.fast_bias);
                let current_fpm = fpm_cap.clamp(0.0, 1.0)
                    * sigmoid(
                        self.gate_fpm.forward_vec(&feature_fpm)[0]
                            + self.fpm_bias
                            + self.fpm_gate_logit_offset,
                    );
                fast_inputs.push(feature_fast);
                fast_targets.push(vec![logit(desired_fast); x.d]);
                fpm_inputs.push(feature_fpm);
                fpm_targets.push(vec![logit(desired_fpm); x.d]);
                let gated_fast = vector_scale(&fast_row, desired_fast);
                let gated_fpm = vector_scale(&fpm_row, desired_fpm);
                out_inputs.push(concat2(&gated_fast, &gated_fpm));
                out_targets.push(target_row.clone());
                fast_bias_grad += desired_fast - current_fast;
                fpm_bias_grad += desired_fpm - current_fpm;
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

    pub fn train_toward_dual_targets_with_caps(
        &mut self,
        x: &Tensor3,
        h_prev: &Tensor2,
        r_fast: &Tensor3,
        r_fpm: &Tensor3,
        fast_target: &Tensor3,
        fpm_target: &Tensor3,
        lr: f32,
        fast_cap: f32,
        fpm_cap: f32,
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
                let fast_target_row = fast_target.row(bi, ti);
                let fpm_target_row = fpm_target.row(bi, ti);
                let fused_target_row = vector_add(
                    &vector_scale(&fast_target_row, 0.5),
                    &vector_scale(&fpm_target_row, 0.5),
                );
                let feature_fast = concat3(&x_row, &h, &fast_row);
                let feature_fpm = concat3(&x_row, &h, &fpm_row);
                let fast_err = mse_vec(&fast_row, &fast_target_row);
                let fpm_err = mse_vec(&fpm_row, &fpm_target_row);
                let sum = fast_err + fpm_err + 1.0e-6;
                let desired_fast = fast_cap.clamp(0.0, 1.0) * clamp01(fpm_err / sum);
                let desired_fpm = fpm_cap.clamp(0.0, 1.0) * clamp01(fast_err / sum);
                let current_fast = fast_cap.clamp(0.0, 1.0)
                    * sigmoid(self.gate_fast.forward_vec(&feature_fast)[0] + self.fast_bias);
                let current_fpm = fpm_cap.clamp(0.0, 1.0)
                    * sigmoid(
                        self.gate_fpm.forward_vec(&feature_fpm)[0]
                            + self.fpm_bias
                            + self.fpm_gate_logit_offset,
                    );
                fast_inputs.push(feature_fast);
                fast_targets.push(vec![logit(desired_fast); x.d]);
                fpm_inputs.push(feature_fpm);
                fpm_targets.push(vec![logit(desired_fpm); x.d]);
                let gated_fast = vector_scale(&fast_row, desired_fast);
                let gated_fpm = vector_scale(&fpm_row, desired_fpm);
                out_inputs.push(concat2(&gated_fast, &gated_fpm));
                out_targets.push(fused_target_row.clone());
                fast_bias_grad += desired_fast - current_fast;
                fpm_bias_grad += desired_fpm - current_fpm;
                loss += mse_vec(&vector_add(&gated_fast, &gated_fpm), &fused_target_row);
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

    pub fn apply_dual_utility_feedback(&mut self, fast_utility: f32, fpm_utility: f32, lr: f32) {
        let fast_signal = fast_utility.clamp(-1.0, 1.0);
        let fpm_signal = fpm_utility.clamp(-1.0, 1.0);
        self.fast_bias = (self.fast_bias + lr * fast_signal).clamp(-4.0, 4.0);
        self.fpm_bias = (self.fpm_bias + 0.5 * lr * fpm_signal).clamp(-4.0, 4.0);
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
    top_k: usize,
    coverage_threshold: f32,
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
            temperature: 1.6,
            h_mix: 0.10,
            top_k: 2,
            coverage_threshold: 0.55,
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
        let mut covered = 0.0;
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
                let probs = sparse_top_k_probs(&softmax(&logits), self.top_k.max(1));
                let max_prob = probs.iter().copied().fold(0.0, f32::max);
                sharpness += max_prob;
                entropy += entropy_of(&probs);
                if max_prob >= self.coverage_threshold {
                    covered += 1.0;
                }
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
        let load_balance_std = stddev(&usage_dist);
        (
            slots,
            token_features,
            weights,
            RoutingDiagnostics {
                mean_routing_entropy: entropy / total,
                slot_utilization: usage_dist,
                max_slot_collapse_ratio: collapse,
                attention_sharpness: sharpness / total,
                coverage: covered / total,
                load_balance_std,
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
            self.temperature = plus[0].max(0.4);
            self.h_mix = plus[1];
            let plus_loss = self.reconstruction_loss(x, memory, h_prev, readback, target);
            grad[i] = (plus_loss - base_loss) / eps;
        }
        self.temperature = (base[0] - lr * grad[0].clamp(-1.0, 1.0)).clamp(0.4, 3.0);
        self.h_mix = (base[1] - lr * grad[1].clamp(-1.0, 1.0)).clamp(-0.25, 0.25);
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
        let (slots, token_features, ownership, route_diag) = self.route(x, memory, h_prev);
        let (recon, read_diag) =
            readback.read_with_ownership(&token_features, &slots, Some(&ownership));
        let coverage = 0.5 * (route_diag.coverage + read_diag.coverage);
        let load_balance = 0.5 * (route_diag.load_balance_std + read_diag.load_balance_std);
        let collapse = route_diag
            .max_slot_collapse_ratio
            .max(read_diag.max_slot_collapse_ratio);
        tensor_mse(&recon, target) + 0.05 * (1.0 - coverage) + 0.02 * load_balance + 0.02 * collapse
    }
}

impl CrossRead {
    pub fn new(d_model: usize, rank: usize) -> Self {
        Self {
            token_query: LowRankLinear::new(d_model, d_model, rank, 2.3),
            slot_key: LowRankLinear::new(d_model, d_model, rank, 2.4),
            slot_value: LowRankLinear::new(d_model, d_model, rank, 2.5),
            temperature: 1.8,
            residual_mix: 0.75,
        }
    }

    pub fn read(
        &self,
        token_features: &Tensor3,
        solved_slots: &Tensor3,
    ) -> (Tensor3, RoutingDiagnostics) {
        self.read_with_ownership(token_features, solved_slots, None)
    }

    pub fn read_with_ownership(
        &self,
        token_features: &Tensor3,
        solved_slots: &Tensor3,
        ownership: Option<&Tensor3>,
    ) -> (Tensor3, RoutingDiagnostics) {
        let mut out = Tensor3::zeros(token_features.b, token_features.k, token_features.d);
        let mut entropy = 0.0;
        let mut sharpness = 0.0;
        let mut covered = 0.0;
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
                let mut probs = softmax(&logits);
                if let Some(owner) = ownership {
                    for (si, prob) in probs.iter_mut().enumerate() {
                        *prob *= owner.get(bi, ti, si).max(1.0e-6);
                    }
                    let norm = probs.iter().sum::<f32>().max(1.0e-6);
                    for prob in &mut probs {
                        *prob /= norm;
                    }
                }
                let max_prob = probs.iter().copied().fold(0.0, f32::max);
                entropy += entropy_of(&probs);
                sharpness += max_prob;
                if max_prob >= 0.55 {
                    covered += 1.0;
                }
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
        let load_balance_std = stddev(&usage_dist);
        (
            out,
            RoutingDiagnostics {
                mean_routing_entropy: entropy / total,
                slot_utilization: usage_dist,
                max_slot_collapse_ratio: collapse,
                attention_sharpness: sharpness / total,
                coverage: covered / total,
                load_balance_std,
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
            self.temperature = plus[0].max(0.4);
            self.residual_mix = plus[1].clamp(0.55, 0.95);
            let plus_loss = tensor_mse(&self.read(token_features, solved_slots).0, target);
            grad[i] = (plus_loss - base_loss) / eps;
        }
        self.temperature = (base[0] - lr * grad[0].clamp(-1.0, 1.0)).clamp(0.4, 3.0);
        self.residual_mix = (base[1] - lr * grad[1].clamp(-1.0, 1.0)).clamp(0.55, 0.95);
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
            candidate_h: 0.8,
            candidate_summary: 0.2,
            gate_h: 0.25,
            gate_summary: 0.30,
            gate_bias: -1.0,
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
    pub fpm_feed: FastAssociativeMemory,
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
    // Phase 6C: residual trainable gate weights (all start at 0 → neutral = heuristic)
    // w_interf removed from trainable set (no variance in this regime), kept as metric.
    // w_fast_loss_proxy removed (redundant with w_fast_loss).
    pub fpm_gate_bias: f32,
    pub fpm_gate_w_sim: f32,
    pub fpm_gate_w_fast_loss: f32,
    pub fpm_gate_w_stage: f32,
    pub fpm_gate_w_op_rms: f32,
    pub fpm_gate_w_gate_curr: f32,
    // Phase 6D-bis: separate EMA for RelativeToBaseline reward mode
    // (must NOT reuse fpm_gate_bias, which is a learned parameter)
    pub fpm_gate_reward_ema: f32,
    // Phase 6E: conditional advantage EMAs
    pub fpm_gate_ema_pos_fast: f32,
    pub fpm_gate_ema_neg_fast: f32,
    pub fpm_gate_ema_high_sim: f32,
    pub fpm_gate_ema_low_sim: f32,
    pub fpm_gate_ema_early: f32,
    pub fpm_gate_ema_mid: f32,
    pub fpm_gate_ema_late: f32,
    pub pre_deq_alpha_entity: f32,
    pub pre_deq_rel_w_x: f32,
    pub pre_deq_rel_w_prev: f32,
    pub pre_deq_rel_w_next: f32,
    pub pre_deq_rel_w_block: f32,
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
            fpm_feed: FastAssociativeMemory::new(fast_entries, config.d_r),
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
            fpm_gate_bias: 0.0,
            fpm_gate_w_sim: 0.0,
            fpm_gate_w_fast_loss: 0.0,
            fpm_gate_w_stage: 0.0,
            fpm_gate_w_op_rms: 0.0,
            fpm_gate_w_gate_curr: 0.0,
            fpm_gate_reward_ema: 0.0,
            fpm_gate_ema_pos_fast: 0.0,
            fpm_gate_ema_neg_fast: 0.0,
            fpm_gate_ema_high_sim: 0.0,
            fpm_gate_ema_low_sim: 0.0,
            fpm_gate_ema_early: 0.0,
            fpm_gate_ema_mid: 0.0,
            fpm_gate_ema_late: 0.0,
            pre_deq_alpha_entity: 0.0,
            pre_deq_rel_w_x: 0.50,
            pre_deq_rel_w_prev: 0.25,
            pre_deq_rel_w_next: 0.15,
            pre_deq_rel_w_block: 0.10,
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
            FpmConditioningMode::TokenState,
            FpmRetrievalQualityMode::Linear,
            PreDeqInputContextMode::Raw,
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
            FpmConditioningMode::TokenState,
            FpmRetrievalQualityMode::Linear,
            PreDeqInputContextMode::Raw,
            use_fast_memory,
            use_fpm_memory,
            write_memory,
            1,
            0.0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_with_train_config(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        step: usize,
        train: &BlockTrainConfig,
        use_fpm_memory: bool,
    ) -> ModelBlockOutput {
        self.slot_count = train.slot_count.max(1);
        self.projection_rank = train.projection_rank.max(1);
        self.mixer_mode = train.mixer_mode;
        self.deq.set_mixer_mode(train.mixer_mode);
        self.fusion.set_fpm_gate_floor(train.fpm_gate_floor);
        self.fusion
            .set_fpm_gate_min_bandwidth(train.fpm_gate_min_bandwidth);
        self.fusion.set_fpm_gate_prior(train.fpm_gate_prior);
        self.fusion
            .set_fpm_gate_logit_offset(train.fpm_gate_logit_offset);

        self.forward_block_with_options_at_step(
            tokens,
            batch,
            block_len,
            h_prev,
            train.field_mode,
            train.fpm_mode,
            train.fpm_conditioning_mode,
            train.fpm_retrieval_quality_mode,
            train.pre_deq_input_context_mode,
            train.use_memory,
            use_fpm_memory && train.use_fpm_memory,
            false,
            train.memory_retrieval_top_k,
            train.memory_retrieval_min_cosine,
            step,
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
        fpm_conditioning_mode: FpmConditioningMode,
        fpm_retrieval_quality_mode: FpmRetrievalQualityMode,
        pre_deq_input_context_mode: PreDeqInputContextMode,
        use_fast_memory: bool,
        use_fpm_memory: bool,
        write_memory: bool,
        retrieval_top_k: usize,
        retrieval_min_cosine: f32,
        step: usize,
    ) -> ModelBlockOutput {
        assert_eq!(h_prev.b, batch);
        let x_raw = self.embed.forward(tokens, batch, block_len);
        let x = build_pre_deq_input_context(
            &x_raw,
            pre_deq_input_context_mode,
            self.pre_deq_alpha_entity,
            self.pre_deq_rel_w_x,
            self.pre_deq_rel_w_prev,
            self.pre_deq_rel_w_next,
            self.pre_deq_rel_w_block,
        );
        let (pre_deq_input_rms, pre_deq_input_cosine, pre_deq_input_shift_rms) =
            tensor3_pair_diagnostics(&x, &x_raw);
        let pre_deq_entity_diagnostics = if matches!(
            pre_deq_input_context_mode,
            PreDeqInputContextMode::ResidualEntity
                | PreDeqInputContextMode::ResidualCompetitiveEntity
                | PreDeqInputContextMode::ResidualRelationEntity
                | PreDeqInputContextMode::ResidualLearnedRelationEntity
        ) {
            pre_deq_entity_diagnostics(
                &x_raw,
                pre_deq_input_context_mode,
                self.pre_deq_rel_w_x,
                self.pre_deq_rel_w_prev,
                self.pre_deq_rel_w_next,
                self.pre_deq_rel_w_block,
            )
        } else {
            PreDeqEntityDiagnostics::default()
        };
        let retrieval_control =
            retrieval_control_for_path(field_mode, retrieval_top_k, retrieval_min_cosine);
        let zero_summary = Tensor2::zeros(batch, x.d);
        let projected = self.memory_projection.project_entries(
            &x,
            h_prev,
            &x,
            &zero_summary,
            &zero_summary,
            FastValueMode::DeltaH,
        );
        let q = sharpen_query_for_path(field_mode, &projected.queries, &x, h_prev);
        let (r_fast, fast_retrieval) = if use_fast_memory {
            let (out, used, stats) = retrieve_latent_bank_with_indices(
                &q,
                &self.fast_memory.keys,
                &self.fast_memory.values,
                self.fast_memory.d_model,
                retrieval_control,
            );
            for idx in used {
                if let Some(meta) = self.fast_memory.meta.get_mut(idx) {
                    meta.usage_count += 1.0;
                    meta.last_used_step = step;
                }
            }
            (out, stats)
        } else {
            (
                Tensor3::zeros(batch, block_len, x.d),
                RetrievalStats::default(),
            )
        };
        let fast_conditioning = build_fpm_conditioning(&x, h_prev, &q, fpm_conditioning_mode);
        let (r_fpm, fpm_retrieval) = if use_fpm_memory {
            self.fpm.retrieve(
                &q,
                &fast_conditioning,
                retrieval_control.top_k,
                retrieval_control.min_cosine,
                fpm_mode,
                fpm_retrieval_quality_mode,
            )
        } else {
            (
                Tensor3::zeros(batch, block_len, x.d),
                RetrievalStats::default(),
            )
        };
        let (fast_gate_cap, fpm_gate_cap, slot_memory_scale) =
            memory_path_controls(field_mode, block_len, self.slot_count);
        let memory =
            self.fusion
                .forward_with_caps(&x, h_prev, &r_fast, &r_fpm, fast_gate_cap, fpm_gate_cap);
        let (
            solve_x,
            solve_memory,
            solve_z,
            conditioned_state,
            z_star,
            summary,
            memory_value_summary,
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
                    summary.clone(),
                    summary,
                    deq_out.iterations,
                    deq_out.residual,
                    RoutingDiagnostics::default(),
                )
            }
            DeqFieldMode::Slots => {
                let damped_memory = scale_tensor3(&memory, slot_memory_scale);
                let (slot_x, token_features, ownership, router_diag) =
                    self.slot_router.route(&x, &damped_memory, h_prev);
                let slot_memory = self
                    .slot_router
                    .route(&damped_memory, &damped_memory, h_prev)
                    .0;
                let deq_out = self.deq.solve(&slot_x, h_prev, &slot_memory);
                let (token_z, read_diag) = self.cross_read.read_with_ownership(
                    &token_features,
                    &deq_out.z_star,
                    Some(&ownership),
                );
                let slot_value_summary = deq_out.z_star.mean_positions();
                let summary = blend_tensor2(&token_z.last_position(), &slot_value_summary, 0.75);
                (
                    slot_x,
                    slot_memory,
                    deq_out.z_star.clone(),
                    token_features,
                    token_z,
                    summary,
                    slot_value_summary,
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
                        coverage: 0.5 * (router_diag.coverage + read_diag.coverage),
                        load_balance_std: 0.5
                            * (router_diag.load_balance_std + read_diag.load_balance_std),
                    },
                )
            }
        };
        let logits = self.decoder.forward(&z_star);
        let h_curr = self.state_update.forward(h_prev, &summary);
        if write_memory {
            let projected = self.memory_projection.project_entries(
                &x,
                h_prev,
                &z_star,
                &h_curr,
                &memory_value_summary,
                FastValueMode::DeltaH,
            );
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
            block_summary: summary,
            memory_value_summary,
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
            fpm_conditioning_rms: fpm_retrieval.mean_conditioning_rms,
            fpm_raw_delta_rms: fpm_retrieval.mean_raw_delta_rms,
            fpm_post_delta_rms: fpm_retrieval.mean_post_delta_rms,
            memory_rms: self.fusion.last_memory_rms,
            fpm_gated_rms: self.fusion.last_fpm_gated_rms,
            fpm_memory_component_rms: self.fusion.last_fpm_memory_component_rms,
            pre_deq_input_rms,
            pre_deq_input_cosine,
            pre_deq_input_shift_rms,
            pre_deq_entity_diagnostics,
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

    pub fn train_memory_gates_from_utility(
        &mut self,
        fast_utility: f32,
        fpm_utility: f32,
        lr: f32,
    ) {
        self.fusion
            .apply_dual_utility_feedback(fast_utility, fpm_utility, lr);
    }

    #[allow(clippy::too_many_arguments)]
    fn pre_deq_context_eval_loss(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        targets: &[u32],
        field_mode: DeqFieldMode,
        fpm_mode: FpmMode,
        fpm_conditioning_mode: FpmConditioningMode,
        fpm_retrieval_quality_mode: FpmRetrievalQualityMode,
        retrieval_top_k: usize,
        retrieval_min_cosine: f32,
        step: usize,
        mode: PreDeqInputContextMode,
    ) -> f32 {
        let out = self.forward_block_with_options_at_step(
            tokens,
            batch,
            block_len,
            h_prev,
            field_mode,
            fpm_mode,
            fpm_conditioning_mode,
            fpm_retrieval_quality_mode,
            mode,
            false,
            false,
            false,
            retrieval_top_k,
            retrieval_min_cosine,
            step,
        );
        block_cross_entropy_loss(&out.logits, targets)
    }

    #[allow(clippy::too_many_arguments)]
    fn train_pre_deq_context_fd(
        &mut self,
        tokens: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        targets: &[u32],
        field_mode: DeqFieldMode,
        fpm_mode: FpmMode,
        fpm_conditioning_mode: FpmConditioningMode,
        fpm_retrieval_quality_mode: FpmRetrievalQualityMode,
        retrieval_top_k: usize,
        retrieval_min_cosine: f32,
        step: usize,
        mode: PreDeqInputContextMode,
        lr: f32,
    ) -> f32 {
        let eps = 1.0e-3;
        let base_entity = self.pre_deq_alpha_entity;
        self.pre_deq_alpha_entity = (base_entity + eps).clamp(-0.50, 0.50);
        let loss_plus = self.pre_deq_context_eval_loss(
            tokens,
            batch,
            block_len,
            h_prev,
            targets,
            field_mode,
            fpm_mode,
            fpm_conditioning_mode,
            fpm_retrieval_quality_mode,
            retrieval_top_k,
            retrieval_min_cosine,
            step,
            mode,
        );
        self.pre_deq_alpha_entity = (base_entity - eps).clamp(-0.50, 0.50);
        let loss_minus = self.pre_deq_context_eval_loss(
            tokens,
            batch,
            block_len,
            h_prev,
            targets,
            field_mode,
            fpm_mode,
            fpm_conditioning_mode,
            fpm_retrieval_quality_mode,
            retrieval_top_k,
            retrieval_min_cosine,
            step,
            mode,
        );
        let grad = ((loss_plus - loss_minus) / (2.0 * eps)).clamp(-1.0, 1.0);
        self.pre_deq_alpha_entity = (base_entity - lr * grad).clamp(-0.50, 0.50);

        if mode == PreDeqInputContextMode::ResidualLearnedRelationEntity {
            for idx in 0..4 {
                let base_weight = match idx {
                    0 => self.pre_deq_rel_w_x,
                    1 => self.pre_deq_rel_w_prev,
                    2 => self.pre_deq_rel_w_next,
                    _ => self.pre_deq_rel_w_block,
                };
                match idx {
                    0 => self.pre_deq_rel_w_x = (base_weight + eps).clamp(-1.0, 1.0),
                    1 => self.pre_deq_rel_w_prev = (base_weight + eps).clamp(-1.0, 1.0),
                    2 => self.pre_deq_rel_w_next = (base_weight + eps).clamp(-1.0, 1.0),
                    _ => self.pre_deq_rel_w_block = (base_weight + eps).clamp(-1.0, 1.0),
                }
                let loss_plus = self.pre_deq_context_eval_loss(
                    tokens,
                    batch,
                    block_len,
                    h_prev,
                    targets,
                    field_mode,
                    fpm_mode,
                    fpm_conditioning_mode,
                    fpm_retrieval_quality_mode,
                    retrieval_top_k,
                    retrieval_min_cosine,
                    step,
                    mode,
                );
                match idx {
                    0 => self.pre_deq_rel_w_x = (base_weight - eps).clamp(-1.0, 1.0),
                    1 => self.pre_deq_rel_w_prev = (base_weight - eps).clamp(-1.0, 1.0),
                    2 => self.pre_deq_rel_w_next = (base_weight - eps).clamp(-1.0, 1.0),
                    _ => self.pre_deq_rel_w_block = (base_weight - eps).clamp(-1.0, 1.0),
                }
                let loss_minus = self.pre_deq_context_eval_loss(
                    tokens,
                    batch,
                    block_len,
                    h_prev,
                    targets,
                    field_mode,
                    fpm_mode,
                    fpm_conditioning_mode,
                    fpm_retrieval_quality_mode,
                    retrieval_top_k,
                    retrieval_min_cosine,
                    step,
                    mode,
                );
                let grad = ((loss_plus - loss_minus) / (2.0 * eps)).clamp(-1.0, 1.0);
                match idx {
                    0 => self.pre_deq_rel_w_x = (base_weight - lr * grad).clamp(-1.0, 1.0),
                    1 => self.pre_deq_rel_w_prev = (base_weight - lr * grad).clamp(-1.0, 1.0),
                    2 => self.pre_deq_rel_w_next = (base_weight - lr * grad).clamp(-1.0, 1.0),
                    _ => self.pre_deq_rel_w_block = (base_weight - lr * grad).clamp(-1.0, 1.0),
                }
            }
        }
        self.pre_deq_context_eval_loss(
            tokens,
            batch,
            block_len,
            h_prev,
            targets,
            field_mode,
            fpm_mode,
            fpm_conditioning_mode,
            fpm_retrieval_quality_mode,
            retrieval_top_k,
            retrieval_min_cosine,
            step,
            mode,
        )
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
        self.train_block_step_with_targets(tokens, &targets, batch, block_len, h_prev, step, train)
    }

    pub fn train_block_step_with_targets(
        &mut self,
        tokens: &[u32],
        targets: &[u32],
        batch: usize,
        block_len: usize,
        h_prev: &Tensor2,
        step: usize,
        train: &BlockTrainConfig,
    ) -> BlockTrainStepOutput {
        assert_eq!(tokens.len(), batch * block_len);
        assert_eq!(targets.len(), batch * block_len);
        self.slot_count = train.slot_count.max(1);
        self.projection_rank = train.projection_rank.max(1);
        self.mixer_mode = train.mixer_mode;
        self.deq.set_mixer_mode(train.mixer_mode);
        self.fusion.set_fpm_gate_floor(train.fpm_gate_floor);
        self.fusion
            .set_fpm_gate_min_bandwidth(train.fpm_gate_min_bandwidth);
        self.fusion.set_fpm_gate_prior(train.fpm_gate_prior);
        self.fusion
            .set_fpm_gate_logit_offset(train.fpm_gate_logit_offset);

        let any_memory_enabled = train.use_memory || train.use_fpm_memory;
        let ablated_without_memory = if any_memory_enabled {
            Some(self.forward_block_with_options_at_step(
                tokens,
                batch,
                block_len,
                h_prev,
                train.field_mode,
                train.fpm_mode,
                train.fpm_conditioning_mode,
                train.fpm_retrieval_quality_mode,
                train.pre_deq_input_context_mode,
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
        let ablated_without_fpm = if train.use_fpm_memory {
            Some(self.forward_block_with_options_at_step(
                tokens,
                batch,
                block_len,
                h_prev,
                train.field_mode,
                train.fpm_mode,
                train.fpm_conditioning_mode,
                train.fpm_retrieval_quality_mode,
                train.pre_deq_input_context_mode,
                train.use_memory,
                false,
                false,
                train.memory_retrieval_top_k,
                train.memory_retrieval_min_cosine,
                step,
            ))
        } else {
            None
        };
        let loss_without_fpm = ablated_without_fpm
            .as_ref()
            .map(|ablated| block_cross_entropy_loss(&ablated.logits, &targets));

        let out = self.forward_block_with_options_at_step(
            tokens,
            batch,
            block_len,
            h_prev,
            train.field_mode,
            train.fpm_mode,
            train.fpm_conditioning_mode,
            train.fpm_retrieval_quality_mode,
            train.pre_deq_input_context_mode,
            train.use_memory,
            train.use_fpm_memory,
            false,
            train.memory_retrieval_top_k,
            train.memory_retrieval_min_cosine,
            step,
        );
        let loss_pre = block_cross_entropy_loss(&out.logits, &targets);
        let pre_deq_context_train_loss = if train.train_pre_deq_context
            && matches!(
                train.pre_deq_input_context_mode,
                PreDeqInputContextMode::ResidualEntity
                    | PreDeqInputContextMode::ResidualCompetitiveEntity
                    | PreDeqInputContextMode::ResidualRelationEntity
                    | PreDeqInputContextMode::ResidualLearnedRelationEntity
            ) {
            self.train_pre_deq_context_fd(
                tokens,
                batch,
                block_len,
                h_prev,
                &targets,
                train.field_mode,
                train.fpm_mode,
                train.fpm_conditioning_mode,
                train.fpm_retrieval_quality_mode,
                train.memory_retrieval_top_k,
                train.memory_retrieval_min_cosine,
                step,
                train.pre_deq_input_context_mode,
                train.pre_deq_context_lr,
            )
        } else {
            loss_pre
        };
        let memory_utility = loss_without_memory
            .map(|loss| loss - loss_pre)
            .unwrap_or(0.0);
        let fast_utility = match (loss_without_memory, loss_without_fpm) {
            (Some(no_mem_loss), Some(fast_only_loss)) => no_mem_loss - fast_only_loss,
            _ => 0.0,
        };
        let fpm_utility = loss_without_fpm.map(|loss| loss - loss_pre).unwrap_or(0.0);
        let target_delta = expand_delta_to_tokens(h_prev, &out.h_curr, block_len);
        let projected_for_memory = self.memory_projection.project_entries(
            &out.x,
            h_prev,
            &out.z_star,
            &out.h_curr,
            &out.memory_value_summary,
            train.value_mode,
        );
        let fpm_conditioning =
            build_fpm_conditioning(&out.x, h_prev, &out.query, train.fpm_conditioning_mode);
        let fpm_target_scale_conditioning = match train.fpm_target_scale_mode {
            FpmTargetScaleMode::ReadCondition => fpm_conditioning.clone(),
            FpmTargetScaleMode::TokenState => {
                build_fpm_conditioning(&out.x, h_prev, &out.query, FpmConditioningMode::TokenState)
            }
        };
        let bootstrap_target_mode = if matches!(
            train.fpm_target_mode,
            FpmTargetMode::FunctionalResidual | FpmTargetMode::UtilityFunctionalMix
        ) {
            FpmTargetMode::ScaledDeltaH
        } else {
            train.fpm_target_mode
        };
        let base_fpm_target_values = build_fpm_feed_values(
            &out.x,
            h_prev,
            &out.h_curr,
            &out.memory_value_summary,
            &fpm_target_scale_conditioning,
            &projected_for_memory.values,
            bootstrap_target_mode,
        );
        let functional_mode = matches!(
            train.fpm_target_mode,
            FpmTargetMode::FunctionalResidual | FpmTargetMode::UtilityFunctionalMix
        );
        let functional_bootstrap_active =
            functional_mode && step < train.fpm_functional_bootstrap_steps;
        let functional_loss_gain = fpm_utility;
        let functional_usefulness =
            if functional_mode && !functional_bootstrap_active && functional_loss_gain > 0.0 {
                (functional_loss_gain / train.fpm_functional_gain_scale.max(1.0e-6)).clamp(0.0, 1.0)
            } else {
                0.0
            };
        let functional_residual = ablated_without_fpm
            .as_ref()
            .map(|without_fpm| out.z_star.add_scaled(&without_fpm.z_star, -1.0));
        let functional_residual_rms = functional_residual.as_ref().map_or(0.0, tensor3_rms);
        let fpm_target_values = match train.fpm_target_mode {
            FpmTargetMode::UtilityAlignedDelta => utility_align_fpm_targets(
                &base_fpm_target_values,
                &out.memory,
                fpm_utility,
                batch,
                block_len,
            ),
            FpmTargetMode::FunctionalResidual => {
                if functional_bootstrap_active {
                    utility_align_fpm_targets(
                        &base_fpm_target_values,
                        &out.memory,
                        fpm_utility,
                        batch,
                        block_len,
                    )
                } else {
                    functional_residual
                        .as_ref()
                        .map(|residual| {
                            residual
                                .data
                                .chunks(residual.d)
                                .map(|row| vector_scale(&row.to_vec(), functional_usefulness))
                                .collect()
                        })
                        .unwrap_or_else(|| vec![vec![0.0; out.x.d]; batch * block_len])
                }
            }
            FpmTargetMode::UtilityFunctionalMix => {
                let utility_targets = utility_align_fpm_targets(
                    &base_fpm_target_values,
                    &out.memory,
                    fpm_utility,
                    batch,
                    block_len,
                );
                if functional_bootstrap_active {
                    utility_targets
                } else {
                    let mix = train.fpm_functional_mix.clamp(0.0, 1.0);
                    let functional_targets = functional_residual
                        .as_ref()
                        .map(|residual| {
                            residual
                                .data
                                .chunks(residual.d)
                                .map(|row| vector_scale(&row.to_vec(), functional_usefulness))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_else(|| vec![vec![0.0; out.x.d]; batch * block_len]);
                    utility_targets
                        .iter()
                        .zip(functional_targets.iter())
                        .map(|(utility, functional)| {
                            utility
                                .iter()
                                .zip(functional.iter())
                                .map(|(u, f)| (1.0 - mix) * u + mix * f)
                                .collect()
                        })
                        .collect()
                }
            }
            _ => base_fpm_target_values,
        };
        let fpm_target = tensor3_from_rows(batch, block_len, out.x.d, &fpm_target_values);
        let functional_target_rms = if functional_mode && !functional_bootstrap_active {
            tensor3_rms(&fpm_target)
        } else {
            0.0
        };
        let functional_target_cosine = if functional_mode && !functional_bootstrap_active {
            tensor3_mean_row_cosine(&out.r_fpm, &fpm_target)
        } else {
            0.0
        };
        let fpm_key_tensor =
            tensor3_from_rows(batch, block_len, out.x.d, &projected_for_memory.keys);
        let fpm_value_tensor =
            tensor3_from_rows(batch, block_len, out.x.d, &projected_for_memory.values);
        let fpm_condition_tensor =
            tensor3_from_rows(batch, block_len, out.x.d, &projected_for_memory.conditions);
        let fpm_handoff_key_rms = tensor3_rms(&fpm_key_tensor);
        let fpm_handoff_value_rms = tensor3_rms(&fpm_value_tensor);
        let fpm_handoff_condition_rms = tensor3_rms(&fpm_condition_tensor);
        let fpm_handoff_read_condition_rms = tensor3_rms(&fpm_conditioning);
        let fpm_handoff_x_key_cosine = tensor3_mean_row_cosine(&out.x, &fpm_key_tensor);
        let fpm_handoff_x_value_cosine = tensor3_mean_row_cosine(&out.x, &fpm_value_tensor);
        let fpm_handoff_x_condition_cosine = tensor3_mean_row_cosine(&out.x, &fpm_condition_tensor);
        let fpm_handoff_x_read_condition_cosine =
            tensor3_mean_row_cosine(&out.x, &fpm_conditioning);
        let fpm_handoff_x_target_cosine = tensor3_mean_row_cosine(&out.x, &fpm_target);
        let fpm_handoff_key_condition_cosine =
            tensor3_mean_row_cosine(&fpm_key_tensor, &fpm_condition_tensor);
        let fpm_handoff_write_read_condition_cosine =
            tensor3_mean_row_cosine(&fpm_condition_tensor, &fpm_conditioning);
        let fpm_handoff_value_target_cosine =
            tensor3_mean_row_cosine(&fpm_value_tensor, &fpm_target);
        let fpm_handoff_condition_target_cosine =
            tensor3_mean_row_cosine(&fpm_condition_tensor, &fpm_target);
        let fpm_handoff_read_condition_target_cosine =
            tensor3_mean_row_cosine(&fpm_conditioning, &fpm_target);
        let fused_target = blend_tensor3(&target_delta, &fpm_target, 0.5);
        let state_update_loss = if train.train_state_update {
            self.state_update
                .train_toward_summary(h_prev, &out.block_summary, train.state_lr)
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
                &out.memory_value_summary,
                train.value_mode,
                train.memory_projection_lr,
            )
        } else {
            self.memory_projection.transition_loss(
                &out.x,
                h_prev,
                &out.z_star,
                &out.h_curr,
                &out.memory_value_summary,
                train.value_mode,
            )
        };
        let fast_retrieval_loss = tensor_mse(&out.r_fast, &target_delta);
        let fpm_retrieval_loss = tensor_mse(&out.r_fpm, &fpm_target);
        let fpm_operator_target_cosine = tensor3_mean_row_cosine(&out.r_fpm, &fpm_target);
        let fpm_operator_norm_mse =
            fpm_retrieval_loss / (tensor3_rms(&fpm_target).powi(2) + 1.0e-6);
        let (fast_gate_cap, base_fpm_gate_cap, _) =
            memory_path_controls(train.field_mode, block_len, self.slot_count);

        // --- Phase 5 rule-based heuristic multiplier (always computed as prior) ---
        let (heuristic_m, _interf) = if train.fpm_conditional_gate {
            let fpm_sim = out.fpm_retrieval_similarity;
            let interf = compute_fpm_interference(&self.fpm.proto_keys);
            let reward_driven_gate = matches!(
                train.fpm_gate_reward_mode,
                FpmGateRewardMode::RetrievalAdvantage
            );
            let mut m = if !reward_driven_gate && fpm_sim > train.fpm_sim_high {
                0.35_f32
            } else {
                1.0_f32
            };
            if interf > train.fpm_interf_max {
                m *= 0.50;
            }
            if !reward_driven_gate {
                let first_third = train.fpm_cond_total_steps / 3;
                let second_third = 2 * train.fpm_cond_total_steps / 3;
                if step < first_third {
                    m *= 1.15;
                } else if step >= second_third {
                    m *= 0.75;
                }
            }
            (m, interf)
        } else {
            (1.0_f32, compute_fpm_interference(&self.fpm.proto_keys))
        };

        // --- Phase 6C: learnable residual delta over heuristic ---
        // multiplier = clamp(heuristic_m * (1 + 0.25 * tanh(linear(features))), 0.10, 1.25)
        // All weights start at 0 → at init learned_delta=0 → multiplier = heuristic_m exactly.
        // Phase 6C changes:
        //   - w_interf removed from trainable set (no variance in this regime), kept as metric.
        //   - w_fast_loss_proxy removed (redundant with w_fast_loss).
        //   - 5 features remain: sim, fast_loss, stage, op_rms, gate_curr.
        let fpm_op_rms = tensor3_rms(&out.r_fpm);
        let fpm_target_rms = tensor3_rms(&fpm_target);
        let gate_stage_progress =
            (step as f32 / train.fpm_cond_total_steps.max(1) as f32).clamp(0.0, 1.0);
        let gate_heuristic_target = (base_fpm_gate_cap * heuristic_m).clamp(0.0, 1.0);
        let gate_sim_feature = (out.fpm_retrieval_similarity - train.fpm_sim_high).clamp(-1.0, 1.0);
        let gate_loss_feature = ((fast_retrieval_loss - fpm_retrieval_loss)
            / (fast_retrieval_loss + fpm_retrieval_loss + 1.0e-6))
            .clamp(-1.0, 1.0);
        let gate_stage_feature = (2.0 * gate_stage_progress - 1.0).clamp(-1.0, 1.0);
        let gate_op_rms_feature =
            ((fpm_op_rms - fpm_target_rms) / (fpm_target_rms + 1.0e-6)).clamp(-1.0, 1.0);
        let gate_curr_feature = (out.fpm_gate_mean - gate_heuristic_target).clamp(-1.0, 1.0);
        let use_conditional_bias = !matches!(
            train.fpm_gate_reward_mode,
            FpmGateRewardMode::ConditionalAdvantage | FpmGateRewardMode::ConditionalBalanced
        );
        let gate_bias_term = if use_conditional_bias {
            self.fpm_gate_bias
        } else {
            0.0
        };
        let (learned_delta, tanh_d) = if train.fpm_trainable_gate {
            let u = gate_bias_term
                + self.fpm_gate_w_sim * gate_sim_feature
                + self.fpm_gate_w_fast_loss * gate_loss_feature
                + self.fpm_gate_w_stage * gate_stage_feature
                + self.fpm_gate_w_op_rms * gate_op_rms_feature
                + self.fpm_gate_w_gate_curr * gate_curr_feature;
            let d = u.tanh();
            (0.25 * d, d)
        } else {
            (0.0_f32, 0.0_f32)
        };
        let fpm_gate_multiplier = (heuristic_m * (1.0 + learned_delta)).clamp(0.10, 1.25);
        let fpm_gate_cap = base_fpm_gate_cap * fpm_gate_multiplier;
        let fpm_gate_desired_mean = mean_dual_target_fpm_gate(
            &out.r_fast,
            &out.r_fpm,
            &target_delta,
            &fpm_target,
            fpm_gate_cap,
        );

        let fused_memory_loss = self.fusion.train_toward_dual_targets_with_caps(
            &out.x,
            h_prev,
            &out.r_fast,
            &out.r_fpm,
            &target_delta,
            &fpm_target,
            train.gate_lr,
            fast_gate_cap,
            fpm_gate_cap,
        );

        // --- Phase 6D: analytical gradient update for residual gate weights ---
        // Policy reward is computed according to fpm_gate_reward_mode:
        //   UtilityOnly:        reward = fpm_utility
        //   Normalized:         reward = fpm_utility / (fast_retrieval_loss + fpm_retrieval_loss + 1e-6)
        //   RelativeToBaseline: reward = fpm_utility - running_mean_fpm_utility
        //   RetrievalAdvantage: reward tracks whether FPM retrieval beats fast retrieval
        //   Original:           reward = fpm_utility - fast_retrieval_loss
        // g_m = -base * d_fpm * policy_reward  (negative sign: when reward > 0, gradient pushes
        //   bias up → multiplier up → gate opens. When reward < 0, bias down → gate closes.)
        // L2 decay is adaptive: strong early (protect heuristic), weak late (allow learning).
        let mut fpm_gate_policy_reward = 0.0_f32;
        let mut fpm_gate_g_m = 0.0_f32;
        let mut fpm_gate_g_u = 0.0_f32;
        let mut fpm_gate_lambda = 0.0_f32;
        // Phase 6E: conditional advantage baseline (0.0 for non-ConditionalAdvantage modes)
        let mut fpm_gate_cond_baseline = 0.0_f32;
        if train.fpm_trainable_gate {
            let fpm_err = tensor_mse(&out.r_fpm, &fpm_target);
            let fast_err_scalar = fast_retrieval_loss;
            let sum = fpm_err + fast_err_scalar + 1.0e-6;
            // Hybrid credit confidence:
            // - relative responsibility keeps a smooth notion of which path is carrying error
            // - contrast confidence suppresses updates when fast and FPM are nearly tied
            // This avoids both the old global-opening bias and the newer contrast-only
            // collapse toward global closing.
            let d_fpm_relative = (fast_err_scalar / sum).clamp(0.0, 1.0);
            let d_fpm_contrast = ((fast_err_scalar - fpm_err).abs() / sum).clamp(0.0, 1.0);
            let d_fpm = 0.5 * d_fpm_relative + 0.5 * d_fpm_contrast;
            // Phase 6D: policy reward signal (can be positive or negative)
            fpm_gate_policy_reward = match train.fpm_gate_reward_mode {
                FpmGateRewardMode::UtilityOnly => fpm_utility,
                FpmGateRewardMode::Normalized => {
                    let denom = fast_retrieval_loss + fpm_retrieval_loss + 1.0e-6;
                    fpm_utility / denom
                }
                FpmGateRewardMode::RelativeToBaseline => {
                    // running mean tracked via fpm_gate_reward_ema (separate from learned bias)
                    let running_mean = self.fpm_gate_reward_ema;
                    fpm_utility - running_mean
                }
                FpmGateRewardMode::ConditionalAdvantage
                | FpmGateRewardMode::ConditionalBalanced => {
                    // Stage progress for conditional bucketing
                    let stage_progress = gate_stage_progress;
                    let stage_bucket = if stage_progress < 1.0 / 3.0 {
                        0
                    } else if stage_progress < 2.0 / 3.0 {
                        1
                    } else {
                        2
                    };
                    let fast_positive = fast_utility > 0.0;
                    let high_sim = out.fpm_retrieval_similarity >= train.fpm_sim_high;
                    // Conditional baselines from EMAs
                    let baseline_fast = if fast_positive {
                        self.fpm_gate_ema_pos_fast
                    } else {
                        self.fpm_gate_ema_neg_fast
                    };
                    let baseline_sim = if high_sim {
                        self.fpm_gate_ema_high_sim
                    } else {
                        self.fpm_gate_ema_low_sim
                    };
                    let baseline_stage = match stage_bucket {
                        0 => self.fpm_gate_ema_early,
                        1 => self.fpm_gate_ema_mid,
                        _ => self.fpm_gate_ema_late,
                    };
                    fpm_gate_cond_baseline =
                        0.40 * baseline_fast + 0.35 * baseline_sim + 0.25 * baseline_stage;
                    let advantage = fpm_utility - fpm_gate_cond_baseline;
                    if matches!(
                        train.fpm_gate_reward_mode,
                        FpmGateRewardMode::ConditionalBalanced
                    ) {
                        if fpm_utility < 0.0 {
                            2.0 * advantage.min(fpm_utility)
                        } else {
                            advantage
                        }
                    } else {
                        advantage
                    }
                }
                FpmGateRewardMode::RetrievalAdvantage => {
                    // Local CE ablations are noisy because FPM can improve the training trajectory
                    // before it improves the immediate loss. Reward the structural condition the
                    // gate actually controls: whether the retrieved FPM operator is a better
                    // target match than the fast-memory read. Keep the utility term as a small
                    // local safety signal, not the primary learning target.
                    let retrieval_advantage = ((fast_retrieval_loss - fpm_retrieval_loss)
                        / (fast_retrieval_loss + fpm_retrieval_loss + 1.0e-6))
                        .clamp(-1.0, 1.0);
                    let local_utility_advantage = fpm_utility - self.fpm_gate_reward_ema;
                    0.01 * retrieval_advantage + 0.25 * local_utility_advantage
                }
                FpmGateRewardMode::Original => fpm_utility - fast_retrieval_loss,
            };
            // Update EMA for RelativeToBaseline mode (decay 0.99)
            self.fpm_gate_reward_ema = 0.99 * self.fpm_gate_reward_ema + 0.01 * fpm_utility;
            // Phase 6E: update conditional advantage EMAs
            {
                let ema_alpha = 0.01;
                let stage_progress = gate_stage_progress;
                let stage_bucket = if stage_progress < 1.0 / 3.0 {
                    0
                } else if stage_progress < 2.0 / 3.0 {
                    1
                } else {
                    2
                };
                let fast_positive = fast_utility > 0.0;
                let high_sim = out.fpm_retrieval_similarity >= train.fpm_sim_high;
                if fast_positive {
                    self.fpm_gate_ema_pos_fast =
                        (1.0 - ema_alpha) * self.fpm_gate_ema_pos_fast + ema_alpha * fpm_utility;
                } else {
                    self.fpm_gate_ema_neg_fast =
                        (1.0 - ema_alpha) * self.fpm_gate_ema_neg_fast + ema_alpha * fpm_utility;
                }
                if high_sim {
                    self.fpm_gate_ema_high_sim =
                        (1.0 - ema_alpha) * self.fpm_gate_ema_high_sim + ema_alpha * fpm_utility;
                } else {
                    self.fpm_gate_ema_low_sim =
                        (1.0 - ema_alpha) * self.fpm_gate_ema_low_sim + ema_alpha * fpm_utility;
                }
                match stage_bucket {
                    0 => {
                        self.fpm_gate_ema_early =
                            (1.0 - ema_alpha) * self.fpm_gate_ema_early + ema_alpha * fpm_utility;
                    }
                    1 => {
                        self.fpm_gate_ema_mid =
                            (1.0 - ema_alpha) * self.fpm_gate_ema_mid + ema_alpha * fpm_utility;
                    }
                    _ => {
                        self.fpm_gate_ema_late =
                            (1.0 - ema_alpha) * self.fpm_gate_ema_late + ema_alpha * fpm_utility;
                    }
                }
            }
            // g_m negative when reward > 0 → bias -= lr*(negative) → bias increases → multiplier up
            fpm_gate_g_m =
                -base_fpm_gate_cap * d_fpm * fpm_gate_policy_reward * train.fpm_gate_gain;
            // chain through multiplier = heuristic_m * (1 + 0.25 * tanh(u))
            fpm_gate_g_u = fpm_gate_g_m * heuristic_m * 0.25 * (1.0 - tanh_d * tanh_d);
            let lr = train.fpm_gate_lr;
            // Phase 6C: adaptive L2 decay — strong early (protect heuristic), weak late (allow learning)
            fpm_gate_lambda = 1.0e-3_f32
                * (1.0 - step as f32 / train.fpm_cond_total_steps.max(1) as f32).max(0.01);
            if use_conditional_bias {
                self.fpm_gate_bias -= lr * (fpm_gate_g_u + fpm_gate_lambda * self.fpm_gate_bias);
            } else {
                let decay = (1.0 - 10.0 * lr).clamp(0.0, 1.0);
                self.fpm_gate_bias *= decay;
            }
            self.fpm_gate_w_sim -=
                lr * (fpm_gate_g_u * gate_sim_feature + fpm_gate_lambda * self.fpm_gate_w_sim);
            self.fpm_gate_w_fast_loss -= lr
                * (fpm_gate_g_u * gate_loss_feature + fpm_gate_lambda * self.fpm_gate_w_fast_loss);
            self.fpm_gate_w_stage -=
                lr * (fpm_gate_g_u * gate_stage_feature + fpm_gate_lambda * self.fpm_gate_w_stage);
            self.fpm_gate_w_op_rms -= lr
                * (fpm_gate_g_u * gate_op_rms_feature + fpm_gate_lambda * self.fpm_gate_w_op_rms);
            self.fpm_gate_w_gate_curr -= lr
                * (fpm_gate_g_u * gate_curr_feature + fpm_gate_lambda * self.fpm_gate_w_gate_curr);
        }
        let memory_write_score = compute_memory_write_score(
            memory_utility,
            fast_retrieval_loss,
            fused_memory_loss,
            out.fast_retrieval_similarity,
            train.memory_loss_weight_retrieval,
            train.memory_loss_weight_fused,
        );
        let fpm_write_score = compute_fpm_write_score(
            out.projection_diagnostics.projected_key_similarity,
            out.fpm_retrieval_similarity,
            fpm_retrieval_loss,
            fpm_utility,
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
                || memory_write_score >= train.memory_write_min_utility);
        if memory_written {
            self.fast_memory.write_projected_entries_with_context(
                projected_for_memory.keys.clone(),
                projected_for_memory.values.clone(),
                projected_for_memory.conditions.clone(),
                loss_pre,
                memory_write_score,
                step,
            );
        }
        let mut fpm_projected_count = 0usize;
        let mut feed_scores = Vec::new();
        let mut marginal_scores = Vec::new();
        let mut marginal_conflicts = Vec::new();
        let mut marginal_novelties = Vec::new();
        let mut marginal_redundancies = Vec::new();
        let mut fpm_marginal_accept_count = 0usize;
        let mut fpm_candidate_count = 0;
        self.fpm_feed.last_projected_writes = 0;
        self.fpm_feed.last_projected_merges = 0;

        let fpm_interference_before = compute_fpm_interference(&self.fpm.proto_keys);
        if train.use_fpm_memory || train.consolidate_fpm {
            let total_candidates = projected_for_memory.keys.len();
            fpm_projected_count = total_candidates;
            self.fpm_feed.last_projected_writes = total_candidates;
            for i in 0..total_candidates {
                let k = &projected_for_memory.keys[i];
                let v = &fpm_target_values[i];
                let c = &projected_for_memory.conditions[i];
                let feed_score = compute_fpm_feed_score(
                    k,
                    v,
                    c,
                    &self.fast_memory.keys,
                    &self.fast_memory.values,
                    &self.fpm_feed.keys,
                    &self.fpm_feed.values,
                    fpm_utility,
                );
                let marginal = compute_fpm_marginal_admission(
                    feed_score,
                    k,
                    v,
                    &self.fpm_feed.keys,
                    &self.fpm_feed.values,
                    &self.fpm.proto_keys,
                    &self.fpm.proto_values,
                    train.fpm_marginal_conflict_penalty,
                    train.fpm_marginal_redundancy_penalty,
                    train.fpm_marginal_novelty_bonus,
                );
                let admission_score = if train.fpm_marginal_admission {
                    marginal.score
                } else {
                    feed_score
                };
                feed_scores.push(feed_score);
                marginal_scores.push(marginal.score);
                marginal_conflicts.push(marginal.conflict);
                marginal_novelties.push(marginal.novelty);
                marginal_redundancies.push(marginal.redundancy);
                if marginal.score >= train.fpm_feed_min_score {
                    fpm_marginal_accept_count += 1;
                }
                if admission_score >= train.fpm_feed_min_score {
                    fpm_candidate_count += 1;
                    self.fpm_feed.write_single_projected_entry(
                        k.clone(),
                        v.clone(),
                        c.clone(),
                        loss_pre,
                        feed_score,
                        step,
                    );
                }
            }
            self.fpm_feed.evict_to_capacity(step);
        }

        let fpm_feed_score_mean = if feed_scores.is_empty() {
            0.0
        } else {
            feed_scores.iter().sum::<f32>() / feed_scores.len() as f32
        };
        let fpm_feed_score_max = if feed_scores.is_empty() {
            0.0
        } else {
            feed_scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))
        };
        let fpm_marginal_score_mean = mean_by(&marginal_scores, |x| *x);
        let fpm_candidate_conflict_mean = mean_by(&marginal_conflicts, |x| *x);
        let fpm_candidate_novelty_mean = mean_by(&marginal_novelties, |x| *x);
        let fpm_candidate_redundancy_mean = mean_by(&marginal_redundancies, |x| *x);
        let fpm_marginal_accept_rate = if fpm_projected_count > 0 {
            fpm_marginal_accept_count as f32 / fpm_projected_count as f32
        } else {
            0.0
        };
        let fpm_candidate_accept_rate = if fpm_projected_count > 0 {
            fpm_candidate_count as f32 / fpm_projected_count as f32
        } else {
            0.0
        };
        if any_memory_enabled {
            let fpm_gate_utility =
                fpm_write_score - 0.5 * train.memory_loss_weight_retrieval * fpm_retrieval_loss;
            self.train_memory_gates_from_utility(
                memory_write_score,
                fpm_gate_utility,
                train.gate_lr,
            );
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
        let mut fpm_consolidated_count = 0;
        let mut fpm_consolidation_accept_rate = 0.0;
        if should_consolidate {
            let feed_len_before = self.fpm_feed.len();
            fpm_consolidated_count = self.fpm.consolidate_from_fast_filtered(
                &self.fpm_feed,
                train.fpm_min_usage,
                train.fpm_min_utility,
                train.fpm_min_stability,
                train.fpm_mode,
                train.fpm_operator_lr,
                train.fpm_batch_weighting,
                train.fpm_batch_damping,
            );
            fpm_consolidation_accept_rate =
                fpm_consolidated_count as f32 / feed_len_before.max(1) as f32;
        }
        let fpm_interference_after = compute_fpm_interference(&self.fpm.proto_keys);
        let post_logits = self.decoder.forward(&out.z_star);
        let loss_post = block_cross_entropy_loss(&post_logits, &targets);
        let (fast_gate_bias, fpm_gate_bias) = self.fusion.biases();
        let deq_iterations_without_memory = ablated_without_memory
            .as_ref()
            .map_or(out.deq_iterations, |ablated| ablated.deq_iterations);
        let deq_residual_without_memory = ablated_without_memory
            .as_ref()
            .map_or(out.deq_residual, |ablated| ablated.deq_residual);
        let fpm_replay_utility = loss_without_fpm.map(|loss| loss - loss_pre).unwrap_or(0.0);
        let metrics = BlockTrainMetrics {
            loss_pre,
            loss_train: train_out.as_ref().map_or(loss_pre, |out| out.loss),
            loss_post,
            memory_utility,
            fast_utility,
            memory_write_score,
            fpm_write_score,
            memory_written,
            fast_entries: self.fast_memory.len(),
            fpm_feed_entries: self.fpm_feed.len(),
            fpm_prototypes: self.fpm.len(),
            fast_usage_mean: self.fast_memory.usage_mean(),
            fast_utility_mean: self.fast_memory.utility_mean(),
            fast_merge_rate: self.fast_memory.projected_merge_rate(),
            fast_key_similarity_mean: self.fast_memory.key_similarity_mean(),
            fpm_usage_mean: self.fpm.usage_mean(),
            fpm_stability_mean: self.fpm.stability_mean(),
            transition_consistency_loss: tensor_mse(&out.memory, &fused_target),
            fpm_utility,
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
            slot_coverage: out.routing_diagnostics.coverage,
            slot_load_balance_std: out.routing_diagnostics.load_balance_std,
            cross_read_sharpness: out.routing_diagnostics.attention_sharpness,
            value_mix_weights: self.memory_projection.value_mix_weights(train.value_mode),
            fpm_projected_count,
            fpm_feed_count: self.fpm_feed.len(),
            fpm_candidate_count,
            fpm_consolidated_count,
            fpm_candidate_accept_rate,
            fast_write_score_mean: memory_write_score,
            fast_write_score_max: memory_write_score,
            fpm_feed_score_mean,
            fpm_feed_score_max,
            fpm_marginal_score_mean,
            fpm_candidate_conflict_mean,
            fpm_candidate_novelty_mean,
            fpm_candidate_redundancy_mean,
            fpm_marginal_accept_rate,
            fpm_consolidation_accept_rate,
            fpm_replay_utility,
            fpm_target_rms: tensor3_rms(&fpm_target),
            fpm_conditioning_rms: out.fpm_conditioning_rms,
            fpm_handoff_key_rms,
            fpm_handoff_value_rms,
            fpm_handoff_condition_rms,
            fpm_handoff_read_condition_rms,
            fpm_handoff_x_key_cosine,
            fpm_handoff_x_value_cosine,
            fpm_handoff_x_condition_cosine,
            fpm_handoff_x_read_condition_cosine,
            fpm_handoff_x_target_cosine,
            fpm_handoff_key_condition_cosine,
            fpm_handoff_write_read_condition_cosine,
            fpm_handoff_value_target_cosine,
            fpm_handoff_condition_target_cosine,
            fpm_handoff_read_condition_target_cosine,
            fpm_raw_operator_delta_rms: out.fpm_raw_delta_rms,
            fpm_operator_delta_rms: tensor3_rms(&out.r_fpm),
            memory_rms: out.memory_rms,
            fpm_gated_rms: out.fpm_gated_rms,
            fpm_memory_component_rms: out.fpm_memory_component_rms,
            fpm_gated_to_retrieved_ratio: out.fpm_gated_rms / tensor3_rms(&out.r_fpm).max(1.0e-6),
            fpm_component_to_memory_ratio: out.fpm_memory_component_rms
                / out.memory_rms.max(1.0e-6),
            fpm_operator_target_cosine,
            fpm_operator_norm_mse,
            fpm_useful_high_mse: if fpm_utility > 0.0 && fpm_operator_norm_mse > 4.0 {
                1.0
            } else {
                0.0
            },
            fpm_functional_loss_gain: functional_loss_gain,
            fpm_functional_usefulness: functional_usefulness,
            fpm_functional_residual_rms: functional_residual_rms,
            fpm_functional_target_rms: functional_target_rms,
            fpm_functional_target_cosine: functional_target_cosine,
            fpm_functional_bootstrap_active: if functional_bootstrap_active {
                1.0
            } else {
                0.0
            },
            pre_deq_input_rms: out.pre_deq_input_rms,
            pre_deq_input_cosine: out.pre_deq_input_cosine,
            pre_deq_input_shift_rms: out.pre_deq_input_shift_rms,
            pre_deq_alpha_entity: self.pre_deq_alpha_entity,
            pre_deq_rel_w_x: self.pre_deq_rel_w_x,
            pre_deq_rel_w_prev: self.pre_deq_rel_w_prev,
            pre_deq_rel_w_next: self.pre_deq_rel_w_next,
            pre_deq_rel_w_block: self.pre_deq_rel_w_block,
            pre_deq_entity_entropy: out.pre_deq_entity_diagnostics.entropy,
            pre_deq_entity_utilization_std: out.pre_deq_entity_diagnostics.utilization_std,
            pre_deq_entity_collapse_ratio: out.pre_deq_entity_diagnostics.collapse_ratio,
            pre_deq_entity_top1_confidence: out.pre_deq_entity_diagnostics.top1_confidence,
            pre_deq_entity_readback_cosine: out.pre_deq_entity_diagnostics.readback_cosine,
            pre_deq_entity_delta_rms: out.pre_deq_entity_diagnostics.delta_rms,
            pre_deq_context_train_loss,
            fpm_interference_score: compute_fpm_interference(&self.fpm.proto_keys),
            fpm_interference_before,
            fpm_interference_after,
            fpm_group_count: self.fpm.last_group_count(),
            fpm_group_size_mean: self.fpm.last_group_size_mean(),
            fpm_group_value_cosine_mean: self.fpm.last_group_value_cosine_mean(),
            fpm_group_quality_mean: self.fpm.last_group_quality_mean(),
            fpm_group_lr_scale_mean: self.fpm.last_group_lr_scale_mean(),
            fpm_group_lr_mean: self.fpm.last_group_lr_mean(),
            fpm_group_lr_damp_mean: self.fpm.last_group_lr_damp_mean(),
            fpm_group_damped_lr_mean: self.fpm.last_group_damped_lr_mean(),
            fpm_gate_heuristic_m: heuristic_m,
            fpm_gate_learned_delta: learned_delta,
            fpm_gate_multiplier,
            fpm_gate_base_cap: base_fpm_gate_cap,
            fpm_gate_cap,
            fpm_gate_desired_mean,
            fpm_gate_policy_reward,
            fpm_gate_g_m,
            fpm_gate_g_u,
            fpm_gate_lambda,
            fpm_gate_cond_baseline,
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

fn blend_tensor2(primary: &Tensor2, secondary: &Tensor2, primary_weight: f32) -> Tensor2 {
    assert_eq!(primary.b, secondary.b);
    assert_eq!(primary.d, secondary.d);
    let w0 = primary_weight.clamp(0.0, 1.0);
    let w1 = 1.0 - w0;
    Tensor2::from_fn(primary.b, primary.d, |bi, di| {
        w0 * primary.get(bi, di) + w1 * secondary.get(bi, di)
    })
}

fn compose_raw_value_target(
    mode: FastValueMode,
    z_row: &[f32],
    delta_h: &[f32],
    slot_summary: &[f32],
    delta_z: &[f32],
) -> Vec<f32> {
    match mode {
        FastValueMode::Z => z_row.to_vec(),
        FastValueMode::DeltaH => delta_h.to_vec(),
        FastValueMode::ZDelta => {
            vector_add(&vector_scale(z_row, 0.55), &vector_scale(delta_h, 0.45))
        }
        FastValueMode::ZDeltaError => vector_add3(
            &vector_scale(z_row, 0.45),
            &vector_scale(delta_h, 0.35),
            &vector_scale(delta_z, 0.20),
        ),
        FastValueMode::TokenZDeltaH => {
            vector_add(&vector_scale(z_row, 0.5), &vector_scale(delta_h, 0.5))
        }
        FastValueMode::TokenZDeltaHSlotSummary => vector_add3(
            &vector_scale(z_row, 0.5),
            &vector_scale(delta_h, 0.3),
            &vector_scale(slot_summary, 0.2),
        ),
        FastValueMode::TokenZDeltaHSlotSummaryDeltaZ => vector_add4(
            &vector_scale(z_row, 0.45),
            &vector_scale(delta_h, 0.25),
            &vector_scale(slot_summary, 0.20),
            &vector_scale(delta_z, 0.10),
        ),
    }
}

fn weighted_sum2(a: &[f32], b: &[f32], weights: [f32; 2]) -> Vec<f32> {
    vector_add(&vector_scale(a, weights[0]), &vector_scale(b, weights[1]))
}

fn weighted_sum3(a: &[f32], b: &[f32], c: &[f32], weights: [f32; 3]) -> Vec<f32> {
    vector_add3(
        &vector_scale(a, weights[0]),
        &vector_scale(b, weights[1]),
        &vector_scale(c, weights[2]),
    )
}

fn weighted_sum4(a: &[f32], b: &[f32], c: &[f32], d: &[f32], weights: [f32; 4]) -> Vec<f32> {
    vector_add4(
        &vector_scale(a, weights[0]),
        &vector_scale(b, weights[1]),
        &vector_scale(c, weights[2]),
        &vector_scale(d, weights[3]),
    )
}

fn softmax2_logits(logits: [f32; 2]) -> [f32; 2] {
    normalize2([logits[0].exp(), logits[1].exp()])
}

fn softmax3_logits(logits: [f32; 3]) -> [f32; 3] {
    normalize3([logits[0].exp(), logits[1].exp(), logits[2].exp()])
}

fn softmax4_logits(logits: [f32; 4]) -> [f32; 4] {
    normalize4([
        logits[0].exp(),
        logits[1].exp(),
        logits[2].exp(),
        logits[3].exp(),
    ])
}

fn normalize2(weights: [f32; 2]) -> [f32; 2] {
    let sum = (weights[0] + weights[1]).max(1.0e-6);
    [weights[0] / sum, weights[1] / sum]
}

fn normalize3(weights: [f32; 3]) -> [f32; 3] {
    let sum = (weights[0] + weights[1] + weights[2]).max(1.0e-6);
    [weights[0] / sum, weights[1] / sum, weights[2] / sum]
}

fn normalize4(weights: [f32; 4]) -> [f32; 4] {
    let sum = (weights[0] + weights[1] + weights[2] + weights[3]).max(1.0e-6);
    [
        weights[0] / sum,
        weights[1] / sum,
        weights[2] / sum,
        weights[3] / sum,
    ]
}

fn finite_diff_mix2(
    mut weights: [f32; 2],
    mut eval: impl FnMut([f32; 2]) -> f32,
    eps: f32,
) -> [f32; 2] {
    let mut grads = [0.0; 2];
    for i in 0..2 {
        let old = weights[i];
        weights[i] = old + eps;
        let plus = eval(normalize2(weights));
        weights[i] = (old - eps).max(1.0e-4);
        let minus = eval(normalize2(weights));
        weights[i] = old;
        grads[i] = (plus - minus) / (2.0 * eps);
    }
    grads
}

fn finite_diff_mix3(
    mut weights: [f32; 3],
    mut eval: impl FnMut([f32; 3]) -> f32,
    eps: f32,
) -> [f32; 3] {
    let mut grads = [0.0; 3];
    for i in 0..3 {
        let old = weights[i];
        weights[i] = old + eps;
        let plus = eval(normalize3(weights));
        weights[i] = (old - eps).max(1.0e-4);
        let minus = eval(normalize3(weights));
        weights[i] = old;
        grads[i] = (plus - minus) / (2.0 * eps);
    }
    grads
}

fn finite_diff_mix4(
    mut weights: [f32; 4],
    mut eval: impl FnMut([f32; 4]) -> f32,
    eps: f32,
) -> [f32; 4] {
    let mut grads = [0.0; 4];
    for i in 0..4 {
        let old = weights[i];
        weights[i] = old + eps;
        let plus = eval(normalize4(weights));
        weights[i] = (old - eps).max(1.0e-4);
        let minus = eval(normalize4(weights));
        weights[i] = old;
        grads[i] = (plus - minus) / (2.0 * eps);
    }
    grads
}

fn utilities_are_compatible(existing: f32, incoming: f32) -> bool {
    if existing == 0.0 || incoming == 0.0 {
        return true;
    }
    if existing.signum() != incoming.signum() {
        return false;
    }
    let diff = (existing - incoming).abs();
    let tol = 0.05 + 0.50 * existing.abs().max(incoming.abs());
    diff <= tol
}

fn compute_memory_write_score(
    memory_utility: f32,
    fast_retrieval_loss: f32,
    fused_memory_loss: f32,
    fast_retrieval_similarity: f32,
    retrieval_weight: f32,
    fused_weight: f32,
) -> f32 {
    memory_utility + 0.05 * fast_retrieval_similarity
        - retrieval_weight * fast_retrieval_loss
        - fused_weight * fused_memory_loss
}

fn compute_fpm_write_score(
    projected_key_similarity: f32,
    fpm_retrieval_similarity: f32,
    fpm_retrieval_loss: f32,
    fpm_utility: f32,
) -> f32 {
    0.35 * projected_key_similarity + 0.30 * fpm_retrieval_similarity + 0.20 * fpm_utility.max(0.0)
        - 0.30 * fpm_retrieval_loss
}

fn compute_key_recurrence(key: &[f32], fast_keys: &[Vec<f32>], feed_keys: &[Vec<f32>]) -> f32 {
    let mut best = 0.0f32;
    for k in fast_keys {
        best = best.max(cosine(key, k));
    }
    for k in feed_keys {
        best = best.max(cosine(key, k));
    }
    best
}

fn compute_transition_stability(
    key: &[f32],
    value: &[f32],
    fast_keys: &[Vec<f32>],
    fast_values: &[Vec<f32>],
    feed_keys: &[Vec<f32>],
    feed_values: &[Vec<f32>],
) -> f32 {
    let mut best_val_sim = 0.0f32;
    let val_norm = normalized(value.to_vec());
    for (k, v) in fast_keys.iter().zip(fast_values.iter()) {
        if cosine(key, k) > 0.90 {
            let v_norm = normalized(v.clone());
            best_val_sim = best_val_sim.max(cosine(&val_norm, &v_norm));
        }
    }
    for (k, v) in feed_keys.iter().zip(feed_values.iter()) {
        if cosine(key, k) > 0.90 {
            let v_norm = normalized(v.clone());
            best_val_sim = best_val_sim.max(cosine(&val_norm, &v_norm));
        }
    }
    best_val_sim
}

fn compute_key_interference(key: &[f32], feed_keys: &[Vec<f32>]) -> f32 {
    if feed_keys.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for k in feed_keys {
        sum += cosine(key, k);
    }
    sum / feed_keys.len() as f32
}

fn compute_fpm_interference(proto_keys: &[Vec<f32>]) -> f32 {
    if proto_keys.len() <= 1 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut count = 0;
    for i in 0..proto_keys.len() {
        for j in (i + 1)..proto_keys.len() {
            sum += cosine(&proto_keys[i], &proto_keys[j]);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f32
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct FpmMarginalAdmission {
    score: f32,
    conflict: f32,
    novelty: f32,
    redundancy: f32,
}

fn compute_fpm_marginal_admission(
    base_write_score: f32,
    key: &[f32],
    value: &[f32],
    feed_keys: &[Vec<f32>],
    feed_values: &[Vec<f32>],
    proto_keys: &[Vec<f32>],
    proto_values: &[Vec<f32>],
    conflict_penalty: f32,
    redundancy_penalty: f32,
    novelty_bonus_weight: f32,
) -> FpmMarginalAdmission {
    let value_dir = normalized(value.to_vec());
    let mut nearest_feed_key = 0.0f32;
    let mut nearest_proto_key = 0.0f32;
    let mut nearest_key = 0.0f32;
    let mut value_at_nearest_key = 0.0f32;
    let mut best_compatible_value = 0.0f32;

    for (existing_key, existing_value) in feed_keys.iter().zip(feed_values.iter()) {
        let key_sim = cosine(key, existing_key).clamp(-1.0, 1.0);
        nearest_feed_key = nearest_feed_key.max(key_sim);
        let value_sim = cosine(&value_dir, &normalized(existing_value.clone())).clamp(-1.0, 1.0);
        if key_sim > nearest_key {
            nearest_key = key_sim;
            value_at_nearest_key = value_sim;
        }
        if key_sim > 0.85 {
            best_compatible_value = best_compatible_value.max(value_sim);
        }
    }
    for (existing_key, existing_value) in proto_keys.iter().zip(proto_values.iter()) {
        let key_sim = cosine(key, existing_key).clamp(-1.0, 1.0);
        nearest_proto_key = nearest_proto_key.max(key_sim);
        let value_sim = cosine(&value_dir, &normalized(existing_value.clone())).clamp(-1.0, 1.0);
        if key_sim > nearest_key {
            nearest_key = key_sim;
            value_at_nearest_key = value_sim;
        }
        if key_sim > 0.85 {
            best_compatible_value = best_compatible_value.max(value_sim);
        }
    }

    let nearest_key = nearest_key
        .max(nearest_feed_key)
        .max(nearest_proto_key)
        .max(0.0);
    let novelty = ((0.90 - nearest_key) / 0.90).clamp(0.0, 1.0);
    let conflict = if nearest_key > 0.88 && value_at_nearest_key < 0.15 {
        ((nearest_key - 0.88) / 0.12).clamp(0.0, 1.0)
            * ((0.15 - value_at_nearest_key) / 1.15).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let redundancy = if nearest_key > 0.95 && value_at_nearest_key > 0.95 {
        ((nearest_key - 0.95) / 0.05).clamp(0.0, 1.0)
            * ((value_at_nearest_key - 0.95) / 0.05).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let compatible_reinforcement = if nearest_key > 0.85 && best_compatible_value > 0.60 {
        0.15 * nearest_key * best_compatible_value.max(0.0)
    } else {
        0.0
    };
    let marginal_interference_delta =
        (nearest_key - 0.75).clamp(0.0, 1.0) * conflict.max(redundancy);
    let novelty_bonus = novelty_bonus_weight * novelty;
    let score = base_write_score + novelty_bonus + compatible_reinforcement
        - conflict_penalty * conflict
        - redundancy_penalty * redundancy
        - 0.10 * marginal_interference_delta;

    FpmMarginalAdmission {
        score,
        conflict,
        novelty,
        redundancy,
    }
}

fn compute_fpm_feed_score(
    key: &[f32],
    value: &[f32],
    context: &[f32],
    fast_keys: &[Vec<f32>],
    fast_values: &[Vec<f32>],
    feed_keys: &[Vec<f32>],
    feed_values: &[Vec<f32>],
    fpm_utility: f32,
) -> f32 {
    let key_quality = cosine(key, context);
    let key_value_alignment = cosine(key, &normalized(value.to_vec())).abs();
    let recurrence = compute_key_recurrence(key, fast_keys, feed_keys);
    let val_rms = rms(value);
    let context_rms = rms(context);
    let rms_ratio = if context_rms > 1.0e-6 {
        val_rms / context_rms
    } else {
        0.0
    };
    let rms_health = (1.0 - (rms_ratio - 0.10).abs() / 0.20).clamp(0.0, 1.0);
    let transition_stability =
        compute_transition_stability(key, value, fast_keys, fast_values, feed_keys, feed_values);
    let interference = compute_key_interference(key, feed_keys);
    let recurrent_signal = ((recurrence - 0.50) / 0.50).clamp(0.0, 1.0);
    let stable_signal = ((transition_stability - 0.25) / 0.75).clamp(0.0, 1.0);
    let key_signal = ((key_quality - 0.50) / 0.50).clamp(0.0, 1.0);
    let value_signal = key_value_alignment.clamp(0.0, 1.0);
    let utility_signal = fpm_utility.max(0.0).clamp(0.0, 1.0);
    let interference_penalty = interference.max(0.0).clamp(0.0, 1.0);

    0.25 * key_signal
        + 0.15 * value_signal
        + 0.25 * recurrent_signal
        + 0.20 * stable_signal
        + 0.20 * rms_health
        + 0.10 * utility_signal
        - 0.30 * interference_penalty
}

fn build_fpm_feed_values(
    x: &Tensor3,
    h_prev: &Tensor2,
    h_curr: &Tensor2,
    memory_value_summary: &Tensor2,
    conditioning: &Tensor3,
    fast_values: &[Vec<f32>],
    mode: FpmTargetMode,
) -> Vec<Vec<f32>> {
    let mut values = Vec::with_capacity(x.b * x.k);
    for bi in 0..x.b {
        let delta_h = vector_sub(&h_curr.row(bi), &h_prev.row(bi));
        let summary = memory_value_summary.row(bi);
        for ti in 0..x.k {
            let idx = bi * x.k + ti;
            let value = match mode {
                FpmTargetMode::FastValue => fast_values[idx].clone(),
                FpmTargetMode::DeltaH => delta_h.clone(),
                FpmTargetMode::SlotSummary => summary.clone(),
                FpmTargetMode::SlotSummaryDeltaH => {
                    vector_add(&vector_scale(&summary, 0.65), &vector_scale(&delta_h, 0.35))
                }
                FpmTargetMode::SmoothedDeltaH => vector_scale(&delta_h, 0.85),
                FpmTargetMode::ScaledDeltaH | FpmTargetMode::UtilityAlignedDelta => {
                    let cond = conditioning.row(bi, ti);
                    let delta_rms = rms(&delta_h);
                    if delta_rms <= 1.0e-6 {
                        vec![0.0; delta_h.len()]
                    } else {
                        vector_scale(&delta_h, 0.10 * rms(&cond) / delta_rms)
                    }
                }
                FpmTargetMode::FunctionalResidual => vec![0.0; x.d],
                FpmTargetMode::UtilityFunctionalMix => {
                    let cond = conditioning.row(bi, ti);
                    let delta_rms = rms(&delta_h);
                    if delta_rms <= 1.0e-6 {
                        vec![0.0; delta_h.len()]
                    } else {
                        vector_scale(&delta_h, 0.10 * rms(&cond) / delta_rms)
                    }
                }
                FpmTargetMode::HybridPhysical => {
                    vector_add(&vector_scale(&delta_h, 0.80), &vector_scale(&summary, 0.20))
                }
            };
            values.push(value);
        }
    }
    values
}

fn utility_align_fpm_targets(
    base_targets: &[Vec<f32>],
    memory: &Tensor3,
    fpm_utility: f32,
    batch: usize,
    block_len: usize,
) -> Vec<Vec<f32>> {
    let utility_weight = (fpm_utility.max(0.0) / 0.02).clamp(0.0, 0.65);
    if utility_weight <= 0.0 {
        return base_targets.to_vec();
    }
    let mut values = Vec::with_capacity(base_targets.len());
    for bi in 0..batch {
        for ti in 0..block_len {
            let idx = bi * block_len + ti;
            let base = &base_targets[idx];
            let target_rms = rms(base);
            let mut useful_dir = memory.row(bi, ti);
            renorm_vec_rms(&mut useful_dir, target_rms);
            values.push(vector_add(
                &vector_scale(base, 1.0 - utility_weight),
                &vector_scale(&useful_dir, utility_weight),
            ));
        }
    }
    values
}

fn build_fpm_conditioning(
    x: &Tensor3,
    h_prev: &Tensor2,
    q: &Tensor3,
    mode: FpmConditioningMode,
) -> Tensor3 {
    match mode {
        FpmConditioningMode::TokenState => Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
            x.get(bi, ti, di) + h_prev.get(bi, di)
        }),
        FpmConditioningMode::NormalizedTokenState => {
            let mut out = Tensor3::zeros(x.b, x.k, x.d);
            for bi in 0..x.b {
                for ti in 0..x.k {
                    let row: Vec<f32> = (0..x.d)
                        .map(|di| x.get(bi, ti, di) + h_prev.get(bi, di))
                        .collect();
                    out.write_row(bi, ti, &normalized(row));
                }
            }
            out
        }
        FpmConditioningMode::QueryState => q.clone(),
        FpmConditioningMode::QueryTokenBlend => Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
            0.5 * (x.get(bi, ti, di) + h_prev.get(bi, di)) + 0.5 * q.get(bi, ti, di)
        }),
    }
}

fn build_pre_deq_input_context(
    x: &Tensor3,
    mode: PreDeqInputContextMode,
    alpha_entity: f32,
    rel_w_x: f32,
    rel_w_prev: f32,
    rel_w_next: f32,
    rel_w_block: f32,
) -> Tensor3 {
    match mode {
        PreDeqInputContextMode::Raw => x.clone(),
        PreDeqInputContextMode::ResidualEntity => {
            build_pre_deq_entity_context_with_weights(x, x, alpha_entity, false)
        }
        PreDeqInputContextMode::ResidualCompetitiveEntity => {
            build_pre_deq_entity_context_with_weights(x, x, alpha_entity, true)
        }
        PreDeqInputContextMode::ResidualRelationEntity => {
            let relation = build_pre_deq_relation_features(x, 0.50, 0.25, 0.15, 0.10);
            build_pre_deq_entity_context_with_weights(x, &relation, alpha_entity, true)
        }
        PreDeqInputContextMode::ResidualLearnedRelationEntity => {
            let relation =
                build_pre_deq_relation_features(x, rel_w_x, rel_w_prev, rel_w_next, rel_w_block);
            build_pre_deq_entity_context_with_weights(x, &relation, alpha_entity, true)
        }
    }
}

fn build_pre_deq_entity_context_with_weights(
    x: &Tensor3,
    routing_x: &Tensor3,
    alpha_entity: f32,
    competitive: bool,
) -> Tensor3 {
    if x.k == 0 || x.d == 0 || alpha_entity.abs() <= 1.0e-8 {
        return x.clone();
    }
    let entity_count = x.k.min(4).max(1);
    let mut out = Tensor3::zeros(x.b, x.k, x.d);

    for bi in 0..x.b {
        let weights = if competitive {
            pre_deq_competitive_entity_weights(routing_x, bi, entity_count)
        } else {
            pre_deq_anchor_entity_weights(routing_x, bi, entity_count)
        };
        let entities = pre_deq_entity_centers_from_weights(x, bi, entity_count, &weights);
        for ti in 0..x.k {
            let x_rms = row_rms3(x, bi, ti);
            let mut delta = vec![0.0f32; x.d];
            let mut delta_ss = 0.0;
            for di in 0..x.d {
                let mut read = 0.0;
                for ei in 0..entity_count {
                    read += weights[ti * entity_count + ei] * entities[ei * x.d + di];
                }
                let scaled = alpha_entity * (read - x.get(bi, ti, di));
                delta[di] = scaled;
                delta_ss += scaled * scaled;
            }
            let delta_rms = (delta_ss / x.d.max(1) as f32).sqrt();
            let scale = if x_rms > 1.0e-6 && delta_rms > 0.20 * x_rms {
                (0.20 * x_rms) / delta_rms
            } else {
                1.0
            };
            for di in 0..x.d {
                out.set(bi, ti, di, x.get(bi, ti, di) + scale * delta[di]);
            }
        }
    }

    out
}

fn pre_deq_entity_anchor(entity_idx: usize, dim_idx: usize) -> f32 {
    let phase = ((entity_idx + 1) * (dim_idx + 3)) as f32 * 0.173;
    phase.sin()
}

fn build_pre_deq_relation_features(
    x: &Tensor3,
    w_x: f32,
    w_prev: f32,
    w_next: f32,
    w_block: f32,
) -> Tensor3 {
    let block_summary = x.mean_positions();
    Tensor3::from_fn(x.b, x.k, x.d, |bi, ti, di| {
        let x_t = x.get(bi, ti, di);
        let prev = if ti > 0 { x.get(bi, ti - 1, di) } else { x_t };
        let next = if ti + 1 < x.k {
            x.get(bi, ti + 1, di)
        } else {
            x_t
        };
        let delta_prev = x_t - prev;
        let delta_next = next - x_t;
        w_x * x_t + w_prev * delta_prev + w_next * delta_next + w_block * block_summary.get(bi, di)
    })
}

fn pre_deq_anchor_entity_weights(x: &Tensor3, bi: usize, entity_count: usize) -> Vec<f32> {
    let mut weights = vec![0.0f32; x.k * entity_count];
    let inv_sqrt_d = 1.0 / (x.d.max(1) as f32).sqrt();
    for ti in 0..x.k {
        let mut max_logit = f32::NEG_INFINITY;
        let mut logits = vec![0.0f32; entity_count];
        for ei in 0..entity_count {
            let mut dot = 0.0;
            for di in 0..x.d {
                dot += x.get(bi, ti, di) * pre_deq_entity_anchor(ei, di);
            }
            let logit = 2.0 * dot * inv_sqrt_d;
            logits[ei] = logit;
            max_logit = max_logit.max(logit);
        }
        let mut denom = 0.0;
        for ei in 0..entity_count {
            let value = (logits[ei] - max_logit).exp();
            weights[ti * entity_count + ei] = value;
            denom += value;
        }
        if denom > 1.0e-8 {
            for ei in 0..entity_count {
                weights[ti * entity_count + ei] /= denom;
            }
        }
    }
    weights
}

fn pre_deq_competitive_entity_weights(x: &Tensor3, bi: usize, entity_count: usize) -> Vec<f32> {
    let mut centers = vec![0.0f32; entity_count * x.d];
    for ei in 0..entity_count {
        let ti = ((ei * x.k) + x.k / 2) / entity_count;
        let ti = ti.min(x.k.saturating_sub(1));
        for di in 0..x.d {
            centers[ei * x.d + di] = x.get(bi, ti, di);
        }
    }

    let mut weights = vec![0.0f32; x.k * entity_count];
    for _ in 0..2 {
        for ti in 0..x.k {
            let mut max_logit = f32::NEG_INFINITY;
            let mut logits = vec![0.0f32; entity_count];
            let mut x_norm = 0.0;
            for di in 0..x.d {
                let v = x.get(bi, ti, di);
                x_norm += v * v;
            }
            let x_norm = x_norm.sqrt().max(1.0e-8);
            for ei in 0..entity_count {
                let mut dot = 0.0;
                let mut c_norm = 0.0;
                for di in 0..x.d {
                    let c = centers[ei * x.d + di];
                    dot += x.get(bi, ti, di) * c;
                    c_norm += c * c;
                }
                let cosine = dot / (x_norm * c_norm.sqrt().max(1.0e-8));
                let logit = 8.0 * cosine;
                logits[ei] = logit;
                max_logit = max_logit.max(logit);
            }
            let mut denom = 0.0;
            for ei in 0..entity_count {
                let value = (logits[ei] - max_logit).exp();
                weights[ti * entity_count + ei] = value;
                denom += value;
            }
            if denom > 1.0e-8 {
                for ei in 0..entity_count {
                    weights[ti * entity_count + ei] /= denom;
                }
            }
        }
        centers = pre_deq_entity_centers_from_weights(x, bi, entity_count, &weights);
    }

    weights
}

fn pre_deq_entity_centers_from_weights(
    x: &Tensor3,
    bi: usize,
    entity_count: usize,
    weights: &[f32],
) -> Vec<f32> {
    let mut entities = vec![0.0f32; entity_count * x.d];
    let mut entity_denoms = vec![0.0f32; entity_count];
    for ti in 0..x.k {
        for ei in 0..entity_count {
            let w = weights[ti * entity_count + ei];
            entity_denoms[ei] += w;
            for di in 0..x.d {
                entities[ei * x.d + di] += w * x.get(bi, ti, di);
            }
        }
    }
    for ei in 0..entity_count {
        let denom = entity_denoms[ei].max(1.0e-8);
        for di in 0..x.d {
            entities[ei * x.d + di] /= denom;
        }
    }
    entities
}

fn pre_deq_entity_diagnostics(
    x: &Tensor3,
    mode: PreDeqInputContextMode,
    rel_w_x: f32,
    rel_w_prev: f32,
    rel_w_next: f32,
    rel_w_block: f32,
) -> PreDeqEntityDiagnostics {
    if x.b == 0 || x.k == 0 || x.d == 0 {
        return PreDeqEntityDiagnostics::default();
    }
    let entity_count = x.k.min(4).max(1);
    let norm_entropy_denom = (entity_count as f32).ln().max(1.0e-8);
    let mut entropy_sum = 0.0;
    let mut top1_sum = 0.0;
    let mut readback_cos_sum = 0.0;
    let mut delta_rms_sum = 0.0;
    let mut collapse_sum = 0.0;
    let mut utilization_std_sum = 0.0;
    let mut batch_count = 0.0f32;
    let mut token_count = 0.0f32;

    for bi in 0..x.b {
        let relation;
        let weights = match mode {
            PreDeqInputContextMode::ResidualCompetitiveEntity => {
                pre_deq_competitive_entity_weights(x, bi, entity_count)
            }
            PreDeqInputContextMode::ResidualRelationEntity => {
                relation = build_pre_deq_relation_features(x, 0.50, 0.25, 0.15, 0.10);
                pre_deq_competitive_entity_weights(&relation, bi, entity_count)
            }
            PreDeqInputContextMode::ResidualLearnedRelationEntity => {
                relation = build_pre_deq_relation_features(
                    x,
                    rel_w_x,
                    rel_w_prev,
                    rel_w_next,
                    rel_w_block,
                );
                pre_deq_competitive_entity_weights(&relation, bi, entity_count)
            }
            _ => pre_deq_anchor_entity_weights(x, bi, entity_count),
        };
        let mut hard_load = vec![0.0f32; entity_count];
        let mut soft_load = vec![0.0f32; entity_count];
        for ti in 0..x.k {
            let mut entropy = 0.0;
            let mut best_ei = 0usize;
            let mut best_w = 0.0f32;
            for ei in 0..entity_count {
                let w = weights[ti * entity_count + ei];
                soft_load[ei] += w;
                if w > best_w {
                    best_w = w;
                    best_ei = ei;
                }
                if w > 1.0e-8 {
                    entropy -= w * w.ln();
                }
            }
            hard_load[best_ei] += 1.0;
            entropy_sum += entropy / norm_entropy_denom;
            top1_sum += best_w;
            token_count += 1.0;
        }

        let entities = pre_deq_entity_centers_from_weights(x, bi, entity_count, &weights);
        for ti in 0..x.k {
            let mut dot = 0.0;
            let mut x_ss = 0.0;
            let mut read_ss = 0.0;
            let mut delta_ss = 0.0;
            for di in 0..x.d {
                let mut read = 0.0;
                for ei in 0..entity_count {
                    read += weights[ti * entity_count + ei] * entities[ei * x.d + di];
                }
                let x_v = x.get(bi, ti, di);
                let delta = read - x_v;
                dot += x_v * read;
                x_ss += x_v * x_v;
                read_ss += read * read;
                delta_ss += delta * delta;
            }
            let denom = (x_ss.sqrt() * read_ss.sqrt()).max(1.0e-8);
            readback_cos_sum += dot / denom;
            delta_rms_sum += (delta_ss / x.d.max(1) as f32).sqrt();
        }

        let mean_soft = x.k as f32 / entity_count as f32;
        let mut util_ss = 0.0;
        let mut max_hard = 0.0f32;
        for ei in 0..entity_count {
            let centered = soft_load[ei] - mean_soft;
            util_ss += centered * centered;
            max_hard = max_hard.max(hard_load[ei]);
        }
        utilization_std_sum += (util_ss / entity_count as f32).sqrt() / mean_soft.max(1.0e-8);
        collapse_sum += max_hard / x.k.max(1) as f32;
        batch_count += 1.0;
    }

    PreDeqEntityDiagnostics {
        entropy: entropy_sum / token_count.max(1.0),
        utilization_std: utilization_std_sum / batch_count.max(1.0),
        collapse_ratio: collapse_sum / batch_count.max(1.0),
        top1_confidence: top1_sum / token_count.max(1.0),
        readback_cosine: readback_cos_sum / token_count.max(1.0),
        delta_rms: delta_rms_sum / token_count.max(1.0),
    }
}

fn row_rms3(t: &Tensor3, bi: usize, ti: usize) -> f32 {
    let mut ss = 0.0;
    for di in 0..t.d {
        let v = t.get(bi, ti, di);
        ss += v * v;
    }
    (ss / t.d.max(1) as f32).sqrt()
}

fn tensor3_pair_diagnostics(a: &Tensor3, b: &Tensor3) -> (f32, f32, f32) {
    assert_same_3d(a, b);
    let rms = tensor3_rms(a);
    let mut shift_ss = 0.0;
    let mut dot = 0.0;
    let mut aa = 0.0;
    let mut bb = 0.0;
    for (x, y) in a.data.iter().zip(b.data.iter()) {
        let diff = x - y;
        shift_ss += diff * diff;
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    let shift = (shift_ss / a.data.len().max(1) as f32).sqrt();
    let cosine = dot / (aa.sqrt() * bb.sqrt()).max(1.0e-8);
    (rms, cosine, shift)
}

fn fpm_entry_quality(meta: &FastMemoryMeta) -> f32 {
    let utility = meta.loss_improvement.max(0.0);
    let usage = (meta.usage_count / (meta.usage_count + 4.0)).clamp(0.0, 1.0);
    let stability = meta.stability.clamp(0.0, 1.0);
    (0.45 * stability + 0.35 * usage + 0.20 * utility).clamp(0.05, 1.0)
}

fn blend_scalar(old: f32, new: f32, alpha: f32) -> f32 {
    let a = alpha.clamp(0.0, 1.0);
    (1.0 - a) * old + a * new
}

fn scale_tensor3(t: &Tensor3, scale: f32) -> Tensor3 {
    Tensor3::from_fn(t.b, t.k, t.d, |bi, ti, di| scale * t.get(bi, ti, di))
}

fn blend_tensor3(primary: &Tensor3, secondary: &Tensor3, primary_weight: f32) -> Tensor3 {
    assert_same_3d(primary, secondary);
    let pw = primary_weight.clamp(0.0, 1.0);
    let sw = 1.0 - pw;
    Tensor3::from_fn(primary.b, primary.k, primary.d, |bi, ti, di| {
        pw * primary.get(bi, ti, di) + sw * secondary.get(bi, ti, di)
    })
}

fn tensor3_from_rows(
    batch: usize,
    token_count: usize,
    d_model: usize,
    rows: &[Vec<f32>],
) -> Tensor3 {
    assert_eq!(rows.len(), batch * token_count);
    let mut out = Tensor3::zeros(batch, token_count, d_model);
    for bi in 0..batch {
        for ti in 0..token_count {
            out.write_row(bi, ti, &rows[bi * token_count + ti]);
        }
    }
    out
}

fn memory_path_controls(
    field_mode: DeqFieldMode,
    block_len: usize,
    slot_count: usize,
) -> (f32, f32, f32) {
    match field_mode {
        DeqFieldMode::Block => (1.0, 1.0, 1.0),
        DeqFieldMode::Slots => {
            let ratio = (slot_count.max(1) as f32 / block_len.max(1) as f32).sqrt();
            let slot_scale = ratio.clamp(0.20, 0.45);
            (0.35, 0.20, slot_scale)
        }
    }
}

fn mean_dual_target_fpm_gate(
    r_fast: &Tensor3,
    r_fpm: &Tensor3,
    fast_target: &Tensor3,
    fpm_target: &Tensor3,
    fpm_cap: f32,
) -> f32 {
    assert_same_3d(r_fast, fast_target);
    assert_same_3d(r_fpm, fpm_target);
    let mut sum_desired = 0.0;
    let mut n = 0usize;
    let cap = fpm_cap.clamp(0.0, 1.0);
    for bi in 0..r_fast.b {
        for ti in 0..r_fast.k {
            let fast_err = mse_vec(&r_fast.row(bi, ti), &fast_target.row(bi, ti));
            let fpm_err = mse_vec(&r_fpm.row(bi, ti), &fpm_target.row(bi, ti));
            sum_desired += cap * clamp01(fast_err / (fast_err + fpm_err + 1.0e-6));
            n += 1;
        }
    }
    sum_desired / n.max(1) as f32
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
    let control = RetrievalControl {
        top_k,
        min_cosine,
        weight_power: 1.0,
    };
    let (out, _, stats) = retrieve_latent_bank_with_indices(query, keys, values, d_model, control);
    (out, stats)
}

fn retrieve_latent_bank_with_indices(
    query: &Tensor3,
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    d_model: usize,
    control: RetrievalControl,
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
            let matches = top_cosine(&q, keys, control.top_k.max(1), control.min_cosine);
            if matches.is_empty() {
                continue;
            }
            let mut weights = Vec::with_capacity(matches.len());
            let mut weight_sum = 0.0;
            for (idx, sim) in &matches {
                used.push(*idx);
                sim_sum += *sim;
                sim_n += 1;
                let w = ((*sim - control.min_cosine.max(0.0)).max(0.0) + 1.0e-3)
                    .powf(control.weight_power.max(1.0));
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
            mean_conditioning_rms: 0.0,
            mean_raw_delta_rms: 0.0,
            mean_post_delta_rms: 0.0,
        },
    )
}

fn retrieval_control_for_path(
    field_mode: DeqFieldMode,
    top_k: usize,
    min_cosine: f32,
) -> RetrievalControl {
    match field_mode {
        DeqFieldMode::Block => RetrievalControl {
            top_k: top_k.max(1),
            min_cosine,
            weight_power: 1.0,
        },
        DeqFieldMode::Slots => RetrievalControl {
            top_k: top_k.max(1).min(2),
            min_cosine: min_cosine.max(0.30),
            weight_power: 4.0,
        },
    }
}

fn sharpen_query_for_path(
    field_mode: DeqFieldMode,
    query: &Tensor3,
    x: &Tensor3,
    h_prev: &Tensor2,
) -> Tensor3 {
    match field_mode {
        DeqFieldMode::Block => query.clone(),
        DeqFieldMode::Slots => Tensor3::from_fn(query.b, query.k, query.d, |bi, ti, di| {
            let anchor = 0.55 * x.get(bi, ti, di) + 0.45 * h_prev.get(bi, di);
            0.35 * query.get(bi, ti, di) + 0.65 * anchor
        }),
    }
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

fn sparse_top_k_probs(probs: &[f32], top_k: usize) -> Vec<f32> {
    if probs.is_empty() {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let keep = top_k.max(1).min(probs.len());
    let mut out = vec![0.0; probs.len()];
    let mut sum = 0.0;
    for (idx, prob) in ranked.into_iter().take(keep) {
        out[idx] = prob;
        sum += prob;
    }
    for value in &mut out {
        *value /= sum.max(1.0e-8);
    }
    out
}

fn entropy_of(probs: &[f32]) -> f32 {
    probs
        .iter()
        .filter(|&&p| p > 1.0e-8)
        .map(|&p| -p * p.ln())
        .sum()
}

fn stddev(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let var = values
        .iter()
        .map(|x| {
            let d = *x - mean;
            d * d
        })
        .sum::<f32>()
        / values.len() as f32;
    var.sqrt()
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

fn vector_add4(a: &[f32], b: &[f32], c: &[f32], d: &[f32]) -> Vec<f32> {
    a.iter()
        .zip(b.iter())
        .zip(c.iter())
        .zip(d.iter())
        .map(|(((w, x), y), z)| w + x + y + z)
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

fn tensor3_mean_row_cosine(a: &Tensor3, b: &Tensor3) -> f32 {
    assert_same_3d(a, b);
    let mut sum = 0.0;
    let mut count = 0usize;
    for bi in 0..a.b {
        for ti in 0..a.k {
            sum += cosine(&a.row(bi, ti), &b.row(bi, ti));
            count += 1;
        }
    }
    sum / count.max(1) as f32
}

fn mean_pairwise_cosine(vectors: &[Vec<f32>]) -> f32 {
    if vectors.len() <= 1 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for i in 0..vectors.len() {
        for j in (i + 1)..vectors.len() {
            sum += cosine(&vectors[i], &vectors[j]);
            count += 1;
        }
    }
    sum / count.max(1) as f32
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

fn renorm_vec_rms(values: &mut [f32], target_rms: f32) {
    let current = rms(values).max(1.0e-6);
    let scale = target_rms.max(0.0) / current;
    if scale < 1.0 {
        for value in values.iter_mut() {
            *value *= scale;
        }
    }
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
        assert!(!model.fast_memory.is_empty());
        assert!(model.fast_memory.keys.len() <= 6);
    }

    #[test]
    fn memory_read_and_write_are_separate_options() {
        let config = small_config();
        let mut model = BlockDeqModel::new(&config, 64, 8);
        let h_prev = Tensor2::zeros(1, config.d_r);
        let tokens = [1, 2, 3, 4];
        let _ = model.forward_block_with_options(&tokens, 1, 4, &h_prev, false, true);
        assert!(!model.fast_memory.is_empty());
        assert!(model.fast_memory.len() <= 4);
        let without_memory = model.forward_block_with_options(&tokens, 1, 4, &h_prev, false, false);
        let with_memory = model.forward_block_with_options(&tokens, 1, 4, &h_prev, true, false);
        assert_ne!(without_memory.memory.data, with_memory.memory.data);
        assert!(model.fast_memory.len() <= 4);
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
        fpm.consolidate_from_fast_filtered(
            &fast,
            1.0,
            0.0,
            0.0,
            FpmMode::OperatorLowRank,
            0.1,
            false,
            false,
        );
        let query = Tensor3::from_fn(1, 1, 2, |_, _, d| if d == 0 { 1.0 } else { 0.0 });
        let conditioning = query.clone();
        let (out, _) = fpm.retrieve(
            &query,
            &conditioning,
            1,
            0.0,
            FpmMode::OperatorLowRank,
            FpmRetrievalQualityMode::Linear,
        );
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
        let projected =
            projection.project_entries(&x, &h_prev, &z, &h_curr, &h_curr, FastValueMode::DeltaH);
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
        let (out, _, stats) = retrieve_latent_bank_with_indices(
            &query,
            &keys,
            &values,
            2,
            RetrievalControl {
                top_k: 2,
                min_cosine: 0.0,
                weight_power: 1.0,
            },
        );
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
        assert!(out.metrics.fast_entries > 0);
        assert!(out.metrics.fast_entries <= 4);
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
