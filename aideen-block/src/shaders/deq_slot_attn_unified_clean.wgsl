struct RunUniforms {
    batch_size: u32,
    d_model: u32,
    h_slots: u32,
    max_iters: u32,
    epsilon: f32,
    damping: f32,
    seq_len: u32,
    residual_alpha: f32,
    debug_enable: u32,
    token_start: u32,
    token_count: u32,
    diag_zero_win: u32,
    diag_one_iter: u32,
    fpm_stage: u32,
    fpm_alpha_m: f32,
    fpm_tau: f32,
}

@group(0) @binding(0) var<uniform> shape: RunUniforms;
@group(0) @binding(1) var<storage, read> S_in: array<f32>;
@group(0) @binding(2) var<storage, read> AllWeights: array<f32>;
@group(0) @binding(3) var<storage, read_write> H_curr: array<f32>;
@group(0) @binding(4) var<storage, read_write> H_next: array<f32>;
@group(0) @binding(5) var<storage, read_write> Scratch: array<f32>;
@group(0) @binding(7) var<storage, read_write> DebugLog: array<f32>;
@group(0) @binding(8) var<storage, read_write> HistCtx: array<f32>;
@group(0) @binding(9) var<storage, read_write> MState: array<f32>;

override SLOT_ATTN_HEAD_DIM: u32 = 32u;
override ENABLE_TOKEN_CARRY: bool = true;
override ENABLE_H_HIST: bool = false;
override ENABLE_HIST_CTX: bool = false;
const SLOT_COORD_USE_BIAS: bool = true;
const SLOT_COORD_LOGIT_GAIN: f32 = 2.0;
const WG_SIZE: u32 = 256u;
const FPM_CACHE_CAP: u32 = 512u;
const MAX_SLOTS: u32 = 8u;
const MAX_SLOT_ATTN_HEAD_DIM: u32 = 32u;
const SLOT_HEAD_CAP: u32 = MAX_SLOTS * MAX_SLOT_ATTN_HEAD_DIM;

var<workgroup> slot_coord_weights: array<f32, MAX_SLOTS>;
var<workgroup> shared_vals: array<f32, WG_SIZE>;
var<workgroup> q_self: array<f32, MAX_SLOT_ATTN_HEAD_DIM>;
var<workgroup> k_cache: array<f32, SLOT_HEAD_CAP>;
var<workgroup> v_cache: array<f32, SLOT_HEAD_CAP>;
var<workgroup> head_mix: array<f32, MAX_SLOT_ATTN_HEAD_DIM>;
var<workgroup> fpm_m_cache: array<f32, FPM_CACHE_CAP>;
var<workgroup> slot_coord_prev: array<f32, MAX_SLOTS>;
var<workgroup> max_delta_seen: f32;
var<workgroup> max_m_delta_seen: f32;
var<workgroup> max_a_delta_seen: f32;
var<workgroup> sum_self_assign_seen: f32;
var<workgroup> sum_assign_entropy_seen: f32;
var<workgroup> sum_slot_move_seen: f32;
var<workgroup> max_err_h_seen: f32;
var<workgroup> max_err_m_seen: f32;
var<workgroup> max_z_seen: f32;
var<workgroup> max_update_ratio_seen: f32;
var<workgroup> max_memctx_rms_seen: f32;
var<workgroup> max_memctx_to_signal_seen: f32;
var<workgroup> rescue_count_seen: f32;
var<workgroup> rescue_recovered_seen: f32;
var<workgroup> dead_slot_seen: f32;
var<workgroup> write_saturation_seen: f32;
var<workgroup> last_delta: f32;
var<workgroup> max_contractivity: f32;
var<workgroup> max_h_seen: f32;
var<workgroup> total_iters_seen: u32;
var<workgroup> failed_hits_seen: u32;
var<workgroup> converged_flag_wg: u32;
// Learnable raw γ per slot for h_currSSM (broadcast from tid==0, squashed before use)
var<workgroup> hhist_gamma_wg: f32;
const H_HIST_GAMMA_SCALE: f32 = 0.1;
const HIST_CTX_SCALE: f32 = 0.05;

fn aw_wq_base(d: u32, h: u32) -> u32 { return 0u; }
fn aw_wk_base(d: u32, h: u32) -> u32 { return h * d * d + h * d; }
fn aw_wv_base(d: u32, h: u32) -> u32 { return aw_wk_base(d, h) + h * d * d + h * d; }
fn aw_wo_base(d: u32, h: u32) -> u32 { return aw_wv_base(d, h) + h * d * d; }
fn aw_win_base(d: u32, h: u32) -> u32 { return aw_wo_base(d, h) + h * d * d; }
fn aw_wx_base(d: u32, h: u32) -> u32 { return aw_win_base(d, h) + h * d * d; }
fn aw_wout_base(d: u32, h: u32) -> u32 { return aw_wx_base(d, h) + d * d; }
fn aw_nscale_base(d: u32, h: u32) -> u32 {
    let aw_wx = aw_wx_base(d, h);
    let aw_wout = aw_wout_base(d, h);
    let aw_alog = aw_wout + d * d;
    return aw_alog + h * d;
}
fn aw_alog_base(d: u32, h: u32) -> u32 { return aw_nscale_base(d, h) - h * d; }
fn aw_hist_base(d: u32, h: u32) -> u32 { return aw_nscale_base(d, h) + d; }
fn hist_mat_len(d: u32) -> u32 { return d * d; }
fn hist_scale_base(d: u32, h_slots: u32) -> u32 { return hist_mat_len(d); }
fn hist_bias_base(d: u32, h_slots: u32) -> u32 { return hist_scale_base(d, h_slots) + h_slots * d; }
fn hist_gate_base(d: u32, h_slots: u32) -> u32 { return hist_bias_base(d, h_slots) + h_slots * d; }
fn slot_anchor_base(d: u32, h_slots: u32) -> u32 { return hist_gate_base(d, h_slots) + h_slots; }
fn hist_delta_base(d: u32, h_slots: u32) -> u32 { return slot_anchor_base(d, h_slots) + h_slots * d; }
fn hist_delta_bias_base(d: u32, h_slots: u32) -> u32 { return hist_delta_base(d, h_slots) + h_slots * d * d; }
fn hist_selective_flag_base(d: u32, h_slots: u32) -> u32 { return hist_delta_bias_base(d, h_slots) + d; }
fn hist_alpha_warmup_factor_base(d: u32, h_slots: u32) -> u32 { return hist_selective_flag_base(d, h_slots) + 1u; }
fn hist_rms_floor_base(d: u32, h_slots: u32) -> u32 { return hist_alpha_warmup_factor_base(d, h_slots) + 1u; }
fn hist_contr_floor_base(d: u32, h_slots: u32) -> u32 { return hist_rms_floor_base(d, h_slots) + 1u; }
fn hist_inject_flag_base(d: u32, h_slots: u32) -> u32 { return hist_contr_floor_base(d, h_slots) + 1u; }
fn hist_minner_zero_base(d: u32, h_slots: u32) -> u32 { return hist_inject_flag_base(d, h_slots) + 1u; }
fn hist_force_nofpm_base(d: u32, h_slots: u32) -> u32 { return hist_minner_zero_base(d, h_slots) + 1u; }
fn hist_prelude_skip_base(d: u32, h_slots: u32) -> u32 { return hist_force_nofpm_base(d, h_slots) + 1u; }
fn hist_loop_force_nofpm_base(d: u32, h_slots: u32) -> u32 { return hist_prelude_skip_base(d, h_slots) + 1u; }
fn signal_zero_base(d: u32, h_slots: u32) -> u32 { return hist_loop_force_nofpm_base(d, h_slots) + 1u; }
fn attn_out_mode_base(d: u32, h_slots: u32) -> u32 { return signal_zero_base(d, h_slots) + 1u; }
fn attn_uniform_base(d: u32, h_slots: u32) -> u32 { return attn_out_mode_base(d, h_slots) + 1u; }
fn attn_freeze_base(d: u32, h_slots: u32) -> u32 { return attn_uniform_base(d, h_slots) + 1u; }
fn signal_scale_base(d: u32, h_slots: u32) -> u32 { return signal_zero_base(d, h_slots) + 7u; }
fn hist_gate_query_base(d: u32, h_slots: u32) -> u32 { return hist_delta_bias_base(d, h_slots) + d + 21u; }
fn w_write_gate_base(d: u32, h_slots: u32) -> u32 { return hist_gate_query_base(d, h_slots) + h_slots * d; }
fn b_write_mem_base(d: u32, h_slots: u32) -> u32 { return w_write_gate_base(d, h_slots) + h_slots * d; }
// γ per slot: after slot_anchor(h*d) + W_delta(h*d²) + b_delta(d) + 21 flags + W_gate_hist(h*d) + W_write_gate(h*d) + b_write_mem(h)
fn hhist_gamma_base(d: u32, h: u32) -> u32 {
    return slot_anchor_base(d, h) + h * d + h * d * d + d + 21u + 2u * h * d + h;
}
// Retain gate (low-rank): W_up (h×d×r), W_down (h×r×d), b_retain (h×d)
// r=32, placed after hhist_gamma (h floats)
const RETAIN_RANK: u32 = 32u;
fn w_retain_up_base(d: u32, h: u32) -> u32 { return hhist_gamma_base(d, h) + h; }
fn w_retain_down_base(d: u32, h: u32) -> u32 { return w_retain_up_base(d, h) + h * d * RETAIN_RANK; }
fn b_retain_base(d: u32, h: u32) -> u32 { return w_retain_down_base(d, h) + h * RETAIN_RANK * d; }
fn w_q_mem_base(d: u32, h: u32) -> u32 { return b_retain_base(d, h) + h * d; }
fn w_k_mem_base(d: u32, h: u32) -> u32 { return w_q_mem_base(d, h) + h * d * RETAIN_RANK; }
fn b_read_mem_base(d: u32, h: u32) -> u32 { return w_k_mem_base(d, h) + h * d * RETAIN_RANK; }

@group(0) @binding(11) var<storage, read_write> H_hist: array<f32>;

override ENABLE_FPM: bool = false;
// Joint DEQ-memory path:
//   (h, m)^(k+1) = Phi((h, m)^k; signal, slot_ctx, anchor)
// Memory participates in the same fixed-point search as the token state.
override FPM_MEM_ITERS: u32 = 1u;
const FPM_ALPHA_H: f32 = 0.2;
const FPM_RESIDUAL_SCALE: f32 = 0.1;
const FPM_RESCUE_RESIDUAL_SCALE: f32 = 0.01;
const FPM_GATE_BIAS: f32 = -1.5;
const FPM_GATE_CLAMP: f32 = 0.5;
const FPM_FATIGUE_RATE: f32 = 0.002;
const FPM_RESCUE_TAIL: u32 = 2u;
const FPM_JOINT_POLICY_STAGE: u32 = 6u;
const FPM_DEAD_THRESHOLD: f32 = 0.01;
// Saturation now refers to near-max use of the slot's write budget.
// Under the old z∈[0, 0.5] clamp, 0.45 meant "almost fully saturated".
// With z reparameterized into [0, 1], the same semantics are recovered by
// checking for near-ceiling utilization instead of mid-range activity.
const FPM_SAT_THRESHOLD: f32 = 0.95;
const FPM_EPS: f32 = 1e-6;
const FPM_HOMEO_MIN_ITERS: u32 = 4u;
const FPM_HOMEO_ALPHA_ERR_SCALE: f32 = 0.15;
const FPM_HOMEO_PLATEAU_TOL: f32 = 0.10;

fn compute_slot_coord(
    tid: u32,
    slot_idx: u32,
    d_model: u32,
    h_slots: u32,
    head_dim: u32,
    signal_token_base: u32,
    alpha_base: u32,
    wq_mat_base: u32,
    wk_bias_root: u32,
    wq_bias_base: u32,
    wo_mat_base: u32,
    attn_base: u32,
) {
    let hist_base = aw_hist_base(d_model, h_slots);
    let slot_anchor_root = hist_base + slot_anchor_base(d_model, h_slots);
    if (tid < h_slots) {
        let ks = tid;
        let ks_off = ks * d_model;
        var sumsq = 0.0;
        for (var j = 0u; j < d_model; j = j + 1u) {
            let src = Scratch[signal_token_base + ks_off + j] + AllWeights[slot_anchor_root + ks_off + j];
            sumsq = sumsq + src * src;
        }
        slot_coord_prev[ks] = sqrt(sumsq / max(1.0, f32(d_model)) + 1.0e-6);
    }
    workgroupBarrier();
    if (head_dim == 32u) {
        let half_head = head_dim / 2u;
        let active_lanes = h_slots * half_head;
        if (tid < active_lanes) {
            let ks = tid / half_head;
            let hd0 = tid % half_head;
            let hd1 = hd0 + half_head;
            let ks_off = ks * d_model;
            let wk_mat_base = aw_wk_base(d_model, h_slots) + ks_off * d_model;
            let wv_mat_base = aw_wv_base(d_model, h_slots) + ks_off * d_model;
            let wk_bias_base = wk_bias_root + ks_off;
            var k0 = select(0.0, AllWeights[wk_bias_base + hd0], SLOT_COORD_USE_BIAS);
            var k1 = select(0.0, AllWeights[wk_bias_base + hd1], SLOT_COORD_USE_BIAS);
            var v0 = 0.0;
            var v1 = 0.0;
            var q0 = 0.0;
            var q1 = 0.0;
            if (ks == slot_idx) {
                q0 = select(0.0, AllWeights[wq_bias_base + hd0], SLOT_COORD_USE_BIAS);
                q1 = select(0.0, AllWeights[wq_bias_base + hd1], SLOT_COORD_USE_BIAS);
            }
            for (var j = 0u; j < d_model; j = j + 1u) {
                let src_val =
                    Scratch[signal_token_base + ks_off + j]
                    + AllWeights[slot_anchor_root + ks_off + j];
                let wk_row = wk_mat_base + j * d_model;
                let wv_row = wv_mat_base + j * d_model;
                k0 = k0 + AllWeights[wk_row + hd0] * src_val;
                k1 = k1 + AllWeights[wk_row + hd1] * src_val;
                v0 = v0 + AllWeights[wv_row + hd0] * src_val;
                v1 = v1 + AllWeights[wv_row + hd1] * src_val;
                if (ks == slot_idx) {
                    let wq_row = wq_mat_base + j * d_model;
                    q0 = q0 + AllWeights[wq_row + hd0] * src_val;
                    q1 = q1 + AllWeights[wq_row + hd1] * src_val;
                }
            }
            let idx0 = ks * head_dim + hd0;
            let idx1 = idx0 + half_head;
            k_cache[idx0] = k0;
            k_cache[idx1] = k1;
            v_cache[idx0] = v0;
            v_cache[idx1] = v1;
            if (ks == slot_idx) {
                q_self[hd0] = q0;
                q_self[hd1] = q1;
            }
        }
    } else {
        for (var idx = tid; idx < h_slots * head_dim; idx = idx + WG_SIZE) {
            let ks = idx / head_dim;
            let hd = idx % head_dim;
            let ks_off = ks * d_model;
            let wk_mat_base = aw_wk_base(d_model, h_slots) + ks_off * d_model;
            let wv_mat_base = aw_wv_base(d_model, h_slots) + ks_off * d_model;
            let wk_bias_base = wk_bias_root + ks_off;
            var k = select(0.0, AllWeights[wk_bias_base + hd], SLOT_COORD_USE_BIAS);
            var v = 0.0;
            var q = 0.0;
            if (ks == slot_idx) {
                q = select(0.0, AllWeights[wq_bias_base + hd], SLOT_COORD_USE_BIAS);
            }
            for (var j = 0u; j < d_model; j = j + 1u) {
                let src_val =
                    Scratch[signal_token_base + ks_off + j]
                    + AllWeights[slot_anchor_root + ks_off + j];
                k = k + AllWeights[wk_mat_base + j * d_model + hd] * src_val;
                v = v + AllWeights[wv_mat_base + j * d_model + hd] * src_val;
                if (ks == slot_idx) {
                    q = q + AllWeights[wq_mat_base + j * d_model + hd] * src_val;
                }
            }
            k_cache[idx] = k;
            v_cache[idx] = v;
            if (ks == slot_idx) {
                q_self[hd] = q;
            }
        }
    }
    workgroupBarrier();

    if (tid < h_slots) {
        let ks = tid;
        var score = 0.0;
        let ks_head = ks * head_dim;
        for (var d = 0u; d < head_dim; d = d + 1u) {
            score = score + q_self[d] * k_cache[ks_head + d];
        }
        // Slot coordination already has identity through signal/residual/slot_anchor.
        // The relational branch should carry cross-slot information, not learn a redundant
        // self-loop that can dominate alpha and destabilize the solve.
        if (h_slots > 1u && ks == slot_idx) {
            slot_coord_weights[ks] = -1.0e30;
        } else {
            slot_coord_weights[ks] =
                score * inverseSqrt(max(1.0, f32(head_dim))) * SLOT_COORD_LOGIT_GAIN;
        }
    }
    workgroupBarrier();
    if (tid == 0u) {
        var max_s = -1e30;
        for (var ks = 0u; ks < h_slots; ks = ks + 1u) {
            max_s = max(max_s, slot_coord_weights[ks]);
        }
        var sum_exp = 0.0;
        for (var ks = 0u; ks < h_slots; ks = ks + 1u) {
            let w = exp(slot_coord_weights[ks] - max_s);
            slot_coord_weights[ks] = w;
            sum_exp = sum_exp + w;
        }
        sum_exp = max(sum_exp, 1e-12);
        for (var ks = 0u; ks < h_slots; ks = ks + 1u) {
            slot_coord_weights[ks] = slot_coord_weights[ks] / sum_exp;
        }
        for (var ks = 0u; ks < h_slots; ks = ks + 1u) {
            Scratch[alpha_base + slot_idx * h_slots + ks] = slot_coord_weights[ks];
        }
    }
    workgroupBarrier();

    for (var h = tid; h < head_dim; h = h + WG_SIZE) {
        var mix = 0.0;
        var mean_v = 0.0;
        for (var ks = 0u; ks < h_slots; ks = ks + 1u) {
            let v = v_cache[ks * head_dim + h];
            mix = mix + slot_coord_weights[ks] * v;
            mean_v = mean_v + v;
        }
        head_mix[h] = mix - mean_v / max(1.0, f32(h_slots));
    }
    workgroupBarrier();
    var head_mix_sumsq = 0.0;
    for (var h = tid; h < head_dim; h = h + WG_SIZE) {
        let mix = head_mix[h];
        head_mix_sumsq = head_mix_sumsq + mix * mix;
    }
    shared_vals[tid] = head_mix_sumsq;
    workgroupBarrier();
    for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
        }
        workgroupBarrier();
    }
    let head_mix_rms = sqrt(shared_vals[0] / max(1.0, f32(head_dim)) + 1.0e-6);

    if (d_model == WG_SIZE * 2u) {
        let d0 = tid;
        let d1 = tid + WG_SIZE;
        var attn0 = 0.0;
        var attn1 = 0.0;
        for (var h = 0u; h < head_dim; h = h + 1u) {
            let mix = head_mix[h] / head_mix_rms;
            attn0 = attn0 + AllWeights[wo_mat_base + h * d_model + d0] * mix;
            attn1 = attn1 + AllWeights[wo_mat_base + h * d_model + d1] * mix;
        }
        Scratch[attn_base + d0] = attn0;
        Scratch[attn_base + d1] = attn1;
    } else {
        for (var d = tid; d < d_model; d = d + WG_SIZE) {
            var attn = 0.0;
            for (var h = 0u; h < head_dim; h = h + 1u) {
                attn = attn + AllWeights[wo_mat_base + h * d_model + d] * (head_mix[h] / head_mix_rms);
            }
            Scratch[attn_base + d] = attn;
        }
    }
    workgroupBarrier();
    var attn_sumsq = 0.0;
    for (var d = tid; d < d_model; d = d + WG_SIZE) {
        let attn = Scratch[attn_base + d];
        attn_sumsq = attn_sumsq + attn * attn;
    }
    shared_vals[tid] = attn_sumsq;
    workgroupBarrier();
    for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let attn_rms = sqrt(shared_vals[0] / max(1.0, f32(d_model)) + 1.0e-6);
        let src_rms = max(slot_coord_prev[slot_idx], 1.0e-3);
        max_h_seen = src_rms / max(attn_rms, 1.0e-6);
    }
    workgroupBarrier();
}

@compute @workgroup_size(256, 1, 1)
fn deq_slot_coord_unified_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let tid = lid.x;
    let batch_idx = wid.x;
    let slot_idx = wid.y;
    // Sequential token processing: wid.z is always 0. Tokens are processed inside the loop below.
    if (batch_idx >= shape.batch_size || slot_idx >= shape.h_slots) { return; }
    let debug_on = shape.debug_enable != 0u;
    if (debug_on && slot_idx == 0u && tid == 0u) {
        // Forward debug progress markers:
        // 101 = entered kernel, 201 = finished token loop, 901 = finalized snapshot.
        DebugLog[8] = 101.0;
        DebugLog[9] = shape.epsilon;
        DebugLog[10] = f32(shape.token_count);
        DebugLog[11] = f32(shape.h_slots);
    }

    let d_model = shape.d_model;
    let h_slots = shape.h_slots;
    let head_dim = min(d_model, SLOT_ATTN_HEAD_DIM);
    let total_elements = h_slots * d_model;
    let slot_offset = slot_idx * d_model;
    // MState layout: [batch, h_slots, d_model, d_model] — d×d outer-product matrix per slot.
    // Sequential token loop updates MState in-place; each token sees the updated M from previous token.
    let mstate_slot_base = (batch_idx * h_slots + slot_idx) * d_model * d_model;
    let signal_span = d_model * h_slots;
    let scratch_stride = signal_span * 3u + h_slots * h_slots;
    let wq_mat_base = aw_wq_base(d_model, h_slots) + slot_idx * d_model * d_model;
    let wk_bias_root = aw_wk_base(d_model, h_slots) + h_slots * d_model * d_model;
    let wq_bias_base = aw_wq_base(d_model, h_slots) + h_slots * d_model * d_model + slot_idx * d_model;
    let wo_mat_base = aw_wo_base(d_model, h_slots) + slot_idx * d_model * d_model;
    let win_base = aw_win_base(d_model, h_slots) + slot_idx * d_model * d_model;
    let slot_anchor_mat_base = aw_hist_base(d_model, h_slots) + slot_anchor_base(d_model, h_slots) + slot_offset;
    let nscale_base = aw_nscale_base(d_model, h_slots);
    let inv_d_model = 1.0 / max(1.0, f32(d_model));
    let zero_win_diag = shape.diag_zero_win != 0u;
    let iter_limit = select(shape.max_iters, 1u, shape.diag_one_iter != 0u);
    let enable_slot_coord = shape.residual_alpha > -1.5;
    // Model A keeps the H-only solve semantics. The joint H/M policy is reserved for the
    // future Model B rollout, so current FPM stages do not override the base DEQ policy.
    let fpm_policy_enabled = ENABLE_FPM && shape.fpm_stage >= FPM_JOINT_POLICY_STAGE;
    let fpm_read_enabled = ENABLE_FPM && shape.fpm_stage >= 2u;
    let fpm_inject_enabled = ENABLE_FPM && shape.fpm_stage >= 3u;
    let fpm_write_enabled = ENABLE_FPM && shape.fpm_stage >= 4u;
    let fpm_persist_enabled = ENABLE_FPM && shape.fpm_stage >= 5u;
    let recurrent_slot_attn_enabled = fpm_policy_enabled;
    let model_a_memory_bootstrap = fpm_inject_enabled && !fpm_policy_enabled;

    if (tid == 0u) {
        max_delta_seen = 0.0;
        max_m_delta_seen = 0.0;
        max_a_delta_seen = 0.0;
        sum_self_assign_seen = 0.0;
        sum_assign_entropy_seen = 0.0;
        sum_slot_move_seen = 0.0;
        max_err_h_seen = 0.0;
        max_err_m_seen = 0.0;
        max_z_seen = 0.0;
        max_update_ratio_seen = 0.0;
        max_memctx_rms_seen = 0.0;
        max_memctx_to_signal_seen = 0.0;
        rescue_count_seen = 0.0;
        rescue_recovered_seen = 0.0;
        dead_slot_seen = 0.0;
        write_saturation_seen = 0.0;
        last_delta = 0.0;
        max_contractivity = 0.0;
        max_h_seen = 1.0;
        total_iters_seen = 0u;
        failed_hits_seen = 0u;
        converged_flag_wg = 0u;
        let slot_probe_base = 520u + slot_idx * 14u;
        let slot_write_base = 640u + slot_idx * 6u;
        DebugLog[slot_probe_base + 2u] = 0.0;
        DebugLog[slot_probe_base + 3u] = 0.0;
        DebugLog[slot_probe_base + 4u] = 0.0;
        DebugLog[slot_probe_base + 5u] = 0.0;
        DebugLog[slot_probe_base + 6u] = 0.0;
        DebugLog[slot_probe_base + 7u] = 0.0;
        DebugLog[slot_probe_base + 8u] = 0.0;
        DebugLog[slot_probe_base + 9u] = 0.0;
        DebugLog[slot_probe_base + 10u] = 0.0;
        DebugLog[slot_probe_base + 11u] = 0.0;
        DebugLog[slot_probe_base + 12u] = 0.0;
        DebugLog[slot_probe_base + 13u] = 0.0;
        DebugLog[slot_write_base + 0u] = 0.0;
        DebugLog[slot_write_base + 1u] = 0.0;
        DebugLog[slot_write_base + 2u] = 0.0;
        DebugLog[slot_write_base + 3u] = 0.0;
        DebugLog[slot_write_base + 4u] = 0.0;
        DebugLog[slot_write_base + 5u] = 0.0;
    }
    workgroupBarrier();

    var exit_err_h_sum = 0.0;
    var exit_err_h_valid_sum = 0.0;
    var exit_iter_sum = 0.0;
    var rescue_entered_sum = 0.0;
    var pre_rescue_converged_sum = 0.0;
    var solve_signal_rms_seen = 0.0;
    var solve_pre_rms_seen = 0.0;
    var solve_fh_rms_seen = 0.0;
    var solve_hprev_rms_seen = 0.0;
    var solve_nscale_abs_seen = 0.0;
    var solve_pre_to_hprev_seen = 0.0;
    var solve_fh_to_hprev_seen = 0.0;
    var solve_attn_rms_seen = 0.0;
    var solve_attn_to_signal_seen = 0.0;
    var solve_attn_scale_seen = 0.0;
    var iter0_err_h_seen = 0.0;
    var iter1_err_h_seen = 0.0;
    var iter0_attn_to_signal_seen = 0.0;
    var iter1_attn_to_signal_seen = 0.0;
    var iter0_attn_scale_seen = 0.0;
    var iter1_attn_scale_seen = 0.0;
    var iter_of_max_err_h_seen = 0.0;
    var iter_of_max_attn_ratio_seen = 0.0;
    var max_err_h_marker_seen = 0.0;
    var max_attn_ratio_marker_seen = 0.0;
    var token_of_max_err_h_seen = 0.0;
    var token_of_max_attn_ratio_seen = 0.0;

    // MState is a d×d matrix read/written directly in the sequential token loop below.
    // fpm_m_cache is used as scratch space for q and v vectors during M read/write.
    if (fpm_inject_enabled && d_model == WG_SIZE * 2u) {
        if (tid < h_slots) {
            slot_coord_weights[tid] = 1.0 / max(1.0, f32(h_slots));
            slot_coord_prev[tid]    = slot_coord_weights[tid];
        }
        workgroupBarrier();
    }

    // Sequential token loop: tokens are processed one at a time.
    // MState is updated after each token; the next token sees the updated M.
    for (var t = 0u; t < shape.token_count; t += 1u) {
        let global_t = shape.token_start + t;
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 186.0;
        }
        let batch_scratch_t = (batch_idx * shape.seq_len + global_t) * scratch_stride;
        let h_base_t = (batch_idx * shape.seq_len + global_t) * total_elements;
        let h_base = h_base_t;  // h_base aliases h_base_t within the token body
        let signal_base = batch_scratch_t + slot_offset;
        let attn_base = batch_scratch_t + signal_span + slot_offset;
        let alpha_base = batch_scratch_t + signal_span * 2u;
        let s_in_base = (batch_idx * shape.seq_len + global_t) * d_model;

        if (d_model == WG_SIZE * 2u) {
            let d0 = tid;
            let d1 = tid + WG_SIZE;
            var inj0 = 0.0;
            var inj1 = 0.0;
            let hist_base = aw_hist_base(d_model, h_slots);
            let signal_zero = AllWeights[hist_base + signal_zero_base(d_model, h_slots)] > 0.5;
            let signal_scale = AllWeights[hist_base + signal_scale_base(d_model, h_slots)];
            if (!zero_win_diag) {
                for (var j = 0u; j < d_model; j = j + 1u) {
                    let s = S_in[s_in_base + j];
                    inj0 = inj0 + AllWeights[win_base + j * d_model + d0] * s;
                    inj1 = inj1 + AllWeights[win_base + j * d_model + d1] * s;
                }
            }
            if (zero_win_diag || signal_zero) {
                inj0 = 0.0;
                inj1 = 0.0;
            } else {
                inj0 = inj0 * signal_scale;
                inj1 = inj1 * signal_scale;
            }
            Scratch[signal_base + d0] = inj0;
            Scratch[signal_base + d1] = inj1;
        } else {
            for (var d_out = tid; d_out < d_model; d_out = d_out + WG_SIZE) {
                var inj = 0.0;
                let hist_base = aw_hist_base(d_model, h_slots);
                let signal_zero = AllWeights[hist_base + signal_zero_base(d_model, h_slots)] > 0.5;
                let signal_scale = AllWeights[hist_base + signal_scale_base(d_model, h_slots)];
                if (!zero_win_diag) {
                    for (var j = 0u; j < d_model; j = j + 1u) {
                        inj = inj + AllWeights[win_base + j * d_model + d_out] * S_in[s_in_base + j];
                    }
                }
                if (zero_win_diag || signal_zero) {
                    inj = 0.0;
                } else {
                    inj = inj * signal_scale;
                }
                Scratch[signal_base + d_out] = inj;
            }
        }
        workgroupBarrier();
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 121.0;
        }

        // H_hist / FPM state: loaded as stop-grad constant before Picard.
        // ENABLE_H_HIST and ENABLE_FPM are mutually exclusive — both use binding 11.
        var h_hist0 = 0.0;
        var h_hist1 = 0.0;
        // fpm_base0/1 removed — fpm_m_cache carries between tokens (initialized before loop)
        var fpm_ctx0 = 0.0;
        var fpm_ctx1 = 0.0;
        var hist_ctx0 = 0.0;
        var hist_ctx1 = 0.0;
        var hist_mem0 = 0.0;
        var hist_mem1 = 0.0;
        if (ENABLE_H_HIST && d_model == WG_SIZE * 2u) {
            h_hist0 = H_hist[h_base + slot_offset + tid];
            h_hist1 = H_hist[h_base + slot_offset + tid + WG_SIZE];
            if (tid == 0u) {
                let gamma_raw = AllWeights[aw_hist_base(d_model, h_slots) + hhist_gamma_base(d_model, h_slots) + slot_idx];
                hhist_gamma_wg = H_HIST_GAMMA_SCALE / (1.0 + exp(-(gamma_raw - 8.0)));
            }
        } else if (ENABLE_HIST_CTX && d_model == WG_SIZE * 2u) {
            let hist_base_t = (batch_idx * shape.seq_len + global_t) * total_elements;
            hist_ctx0 = HistCtx[hist_base_t + slot_offset + tid];
            hist_ctx1 = HistCtx[hist_base_t + slot_offset + tid + WG_SIZE];
        }
        workgroupBarrier();

        if (ENABLE_HIST_CTX && d_model == WG_SIZE * 2u) {
            let hist_sq = hist_ctx0 * hist_ctx0 + hist_ctx1 * hist_ctx1;
            shared_vals[tid] = hist_sq;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let hist_rms = sqrt(shared_vals[0] * inv_d_model + 1e-6);
            hist_mem0 = tanh(hist_ctx0) * (HIST_CTX_SCALE / max(hist_rms, 1e-6));
            hist_mem1 = tanh(hist_ctx1) * (HIST_CTX_SCALE / max(hist_rms, 1e-6));
            workgroupBarrier();
        }

        // ── FPM ctx read (from causal-attention prepass) ──────────────────────────
        // fpm_causal_attn_fwd wrote fpm_ctx to HistCtx before this forward pass.
        // Layout matches h* storage: HistCtx[h_base_t + slot_offset + tid].
        // HistCtx is NOT overwritten with c after Picard; the backward reads it here.
        if (fpm_inject_enabled && d_model == WG_SIZE * 2u) {
            fpm_ctx0 = HistCtx[h_base_t + slot_offset + tid];
            fpm_ctx1 = HistCtx[h_base_t + slot_offset + tid + WG_SIZE];
        }

        let should_init_h = global_t == 0u || !ENABLE_TOKEN_CARRY;
        if (should_init_h) {
            var local_sumsq0 = 0.0;
            // rms from signal only (h_hist excluded — stop-grad, same as hist_ctx)
            for (var d = tid; d < d_model; d = d + WG_SIZE) {
                let sig = Scratch[signal_base + d];
                local_sumsq0 = local_sumsq0 + sig * sig;
            }
            shared_vals[tid] = local_sumsq0;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let sig_rms = sqrt(shared_vals[0] * inv_d_model + 1e-6);
            if (tid == 0u) {
                solve_signal_rms_seen = max(solve_signal_rms_seen, sig_rms);
            }
            if (ENABLE_H_HIST && d_model == WG_SIZE * 2u) {
                // signal normalized, then h_hist added as offset (after normalization)
                H_curr[h_base + slot_offset + tid] =
                    Scratch[signal_base + tid] / max(sig_rms, 1e-6) + hhist_gamma_wg * h_hist0;
                H_curr[h_base + slot_offset + tid + WG_SIZE] =
                    Scratch[signal_base + tid + WG_SIZE] / max(sig_rms, 1e-6) + hhist_gamma_wg * h_hist1;
            } else if (fpm_inject_enabled && d_model == WG_SIZE * 2u) {
                // FPM: init stays token-local; historical memory enters below as explicit mem_ctx.
                H_curr[h_base + slot_offset + tid] =
                    Scratch[signal_base + tid] / max(sig_rms, 1e-6);
                H_curr[h_base + slot_offset + tid + WG_SIZE] =
                    Scratch[signal_base + tid + WG_SIZE] / max(sig_rms, 1e-6);
            } else if (ENABLE_HIST_CTX && d_model == WG_SIZE * 2u) {
                H_curr[h_base + slot_offset + tid] =
                    Scratch[signal_base + tid] / max(sig_rms, 1e-6);
                H_curr[h_base + slot_offset + tid + WG_SIZE] =
                    Scratch[signal_base + tid + WG_SIZE] / max(sig_rms, 1e-6);
            } else {
                for (var d = tid; d < d_model; d = d + WG_SIZE) {
                    H_curr[h_base + slot_offset + d] = Scratch[signal_base + d] / max(sig_rms, 1e-6);
                }
            }
            workgroupBarrier();
        }
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 151.0;
        }

        var iter = 0u;
        var converged = false;
        var token_max_m_delta = 0.0;
        var token_max_a_delta = 0.0;
        var rescue_triggered = false;
        var rescue_recovered = false;
        var converged_before_rescue = false;
        var prev_err_h = 1.0;
        var last_finite_err_h = 1.0;
        let total_iter_limit = iter_limit + select(0u, FPM_RESCUE_TAIL, fpm_policy_enabled);
        while (iter < total_iter_limit && !converged) {
            if (tid == 0u) {
                converged_flag_wg = 0u;
            }
            workgroupBarrier();
            let rescue_active = fpm_policy_enabled && iter >= iter_limit;
            if (rescue_active && !rescue_triggered && tid == 0u) {
                rescue_triggered = true;
                rescue_entered_sum = rescue_entered_sum + 1.0;
                last_delta = 0.0;
            }
            let refresh_slot_coord = enable_slot_coord && iter == 0u;
            if (refresh_slot_coord) {
                compute_slot_coord(
                    tid,
                    slot_idx,
                    d_model,
                    h_slots,
                    head_dim,
                    signal_base - slot_offset,
                    alpha_base,
                    wq_mat_base,
                    wk_bias_root,
                    wq_bias_base,
                    wo_mat_base,
                    attn_base,
                );
            } else if (!enable_slot_coord) {
                if (d_model == WG_SIZE * 2u) {
                    Scratch[attn_base + tid] = 0.0;
                    Scratch[attn_base + tid + WG_SIZE] = 0.0;
                } else {
                    for (var d = tid; d < d_model; d = d + WG_SIZE) {
                        Scratch[attn_base + d] = 0.0;
                    }
                }
                if (tid < h_slots) {
                    slot_coord_weights[tid] = 1.0 / max(1.0, f32(h_slots));
                    slot_coord_prev[tid] = slot_coord_weights[tid];
                }
            }
            workgroupBarrier();
            let slot_attn_scale = select(1.0, max_h_seen, enable_slot_coord);
            // Old k_cache refresh and iter==1 M read removed.
            // fpm_ctx is computed once per token before Picard (see M read block above).

            var local_sumsq = 0.0;
            if (ENABLE_H_HIST && d_model == WG_SIZE * 2u) {
                // h_hist is stop-grad (∂/∂h=0) → excluded from rms denominator
                // same principle as hist_ctx exclusion
                let d0 = tid;
                let d1 = tid + WG_SIZE;
                let h_prev0 = H_curr[h_base + slot_offset + d0];
                let h_prev1 = H_curr[h_base + slot_offset + d1];
                let attn0 = select(0.0, Scratch[attn_base + d0] * slot_attn_scale, recurrent_slot_attn_enabled || iter == 0u);
                let attn1 = select(0.0, Scratch[attn_base + d1] * slot_attn_scale, recurrent_slot_attn_enabled || iter == 0u);
                let h_dep0 = Scratch[signal_base + d0] + h_prev0 + attn0
                           + AllWeights[slot_anchor_mat_base + d0];
                let h_dep1 = Scratch[signal_base + d1] + h_prev1 + attn1
                           + AllWeights[slot_anchor_mat_base + d1];
                H_next[h_base_t + slot_offset + d0] = h_dep0 + hhist_gamma_wg * h_hist0;
                H_next[h_base_t + slot_offset + d1] = h_dep1 + hhist_gamma_wg * h_hist1;
                local_sumsq = h_dep0 * h_dep0 + h_dep1 * h_dep1; // rms from h-dep only
            } else if (fpm_inject_enabled && d_model == WG_SIZE * 2u) {
                // Model A: memory contributes a token-fixed context inside the H-only solve.
                // Like h_hist, it is context from the past, not a fresh H-dependent branch,
                // so it should not inflate the RMS denominator of the H operator itself.
                let d0 = tid;
                let d1 = tid + WG_SIZE;
                let h_prev0 = H_curr[h_base + slot_offset + d0];
                let h_prev1 = H_curr[h_base + slot_offset + d1];
                let attn0 = select(
                    0.0,
                    Scratch[attn_base + d0] * slot_attn_scale,
                    recurrent_slot_attn_enabled || iter == 0u,
                );
                let attn1 = select(
                    0.0,
                    Scratch[attn_base + d1] * slot_attn_scale,
                    recurrent_slot_attn_enabled || iter == 0u,
                );
                let h_dep0 = Scratch[signal_base + d0] + h_prev0 + attn0
                           + AllWeights[slot_anchor_mat_base + d0];
                let h_dep1 = Scratch[signal_base + d1] + h_prev1 + attn1
                           + AllWeights[slot_anchor_mat_base + d1];
                H_next[h_base_t + slot_offset + d0] = h_dep0 + fpm_ctx0;
                H_next[h_base_t + slot_offset + d1] = h_dep1 + fpm_ctx1;
                local_sumsq = h_dep0 * h_dep0 + h_dep1 * h_dep1;
            } else if (ENABLE_HIST_CTX && d_model == WG_SIZE * 2u) {
                let d0 = tid;
                let d1 = tid + WG_SIZE;
                let h_prev0 = H_curr[h_base + slot_offset + d0];
                let h_prev1 = H_curr[h_base + slot_offset + d1];
                let attn0 = select(0.0, Scratch[attn_base + d0] * slot_attn_scale, recurrent_slot_attn_enabled || iter == 0u);
                let attn1 = select(0.0, Scratch[attn_base + d1] * slot_attn_scale, recurrent_slot_attn_enabled || iter == 0u);
                let h_dep0 = Scratch[signal_base + d0] + h_prev0 + attn0
                           + AllWeights[slot_anchor_mat_base + d0] + hist_mem0;
                let h_dep1 = Scratch[signal_base + d1] + h_prev1 + attn1
                           + AllWeights[slot_anchor_mat_base + d1] + hist_mem1;
                H_next[h_base_t + slot_offset + d0] = h_dep0;
                H_next[h_base_t + slot_offset + d1] = h_dep1;
                local_sumsq = h_dep0 * h_dep0 + h_dep1 * h_dep1;
            } else {
                for (var d = tid; d < d_model; d = d + WG_SIZE) {
                    let h_prev = H_curr[h_base + slot_offset + d];
                    let attn = select(0.0, Scratch[attn_base + d] * slot_attn_scale, recurrent_slot_attn_enabled || iter == 0u);
                    let pre = Scratch[signal_base + d]
                        + h_prev
                        + attn
                        + AllWeights[slot_anchor_mat_base + d];
                    H_next[h_base_t + slot_offset + d] = pre;
                    local_sumsq = local_sumsq + pre * pre;
                }
            }
            shared_vals[tid] = local_sumsq;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let rms = sqrt(shared_vals[0] * inv_d_model + 1e-6);

            let alpha_h = select(FPM_ALPHA_H, FPM_ALPHA_H * 0.5, rescue_active);
            var local_delta_h_num = 0.0;
            var local_delta_h_den = 0.0;
            var local_fh_sq = 0.0;
            var local_nscale_abs = 0.0;
            var local_attn_sq = 0.0;
            for (var d = tid; d < d_model; d = d + WG_SIZE) {
                let h_prev = H_curr[h_base + slot_offset + d];
                let nscale = AllWeights[nscale_base + d];
                let attn_val = Scratch[attn_base + d] * slot_attn_scale;
                let f_h = nscale * (H_next[h_base_t + slot_offset + d] / rms);
                let blend = select(shape.damping, alpha_h, fpm_policy_enabled && d_model == WG_SIZE * 2u);
                let val = blend * f_h + (1.0 - blend) * h_prev;
                let delta_h = val - h_prev;
                local_delta_h_num = local_delta_h_num + delta_h * delta_h;
                local_delta_h_den = local_delta_h_den + h_prev * h_prev;
                local_fh_sq = local_fh_sq + f_h * f_h;
                local_nscale_abs = max(local_nscale_abs, abs(nscale));
                local_attn_sq = local_attn_sq + attn_val * attn_val;
                H_curr[h_base + slot_offset + d] = val;
                H_next[h_base_t + slot_offset + d] = val;
            }
            shared_vals[tid] = local_delta_h_num;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let delta_h_num = shared_vals[0];
            shared_vals[tid] = local_delta_h_den;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let hprev_energy = shared_vals[0];
            let delta_h_rms = sqrt(delta_h_num * inv_d_model + 1e-12);
            let err_h_operator = delta_h_rms / max(rms, 1e-6);
            let err_h = err_h_operator;
            let hprev_rms = sqrt(hprev_energy * inv_d_model + 1e-6);
            shared_vals[tid] = local_fh_sq;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let fh_rms = sqrt(shared_vals[0] * inv_d_model + 1e-6);
            shared_vals[tid] = local_attn_sq;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let attn_rms = sqrt(shared_vals[0] * inv_d_model + 1e-6);
            shared_vals[tid] = local_nscale_abs;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = max(shared_vals[tid], shared_vals[tid + stride]);
                }
                workgroupBarrier();
            }
            let nscale_abs = shared_vals[0];
            var local_max_delta_a = 0.0;
            if (fpm_inject_enabled && tid < h_slots) {
                local_max_delta_a = abs(slot_coord_prev[tid] - slot_coord_weights[tid]);
            }
            shared_vals[tid] = local_max_delta_a;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = max(shared_vals[tid], shared_vals[tid + stride]);
                }
                workgroupBarrier();
            }
            let iter_max_delta_a = shared_vals[0];
            // FPM plastic write deferred to once per token after convergence (below).
            // fpm_ctx reads the previous token's frozen memory snapshot:
            // HistCtx[t-1] within the chunk, MState only for the first absolute token.
            // That preserves Picard stability while restoring causal token-to-token memory.
            var local_max_delta_m = 0.0;
            var local_gate = 0.0;
            var local_update_ratio = 0.0;
            var local_delta_m_num = 0.0;
            var local_delta_m_den = 0.0;
            shared_vals[tid] = local_delta_m_num;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let delta_m_num = shared_vals[0];
            shared_vals[tid] = local_delta_m_den;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = shared_vals[tid] + shared_vals[tid + stride];
                }
                workgroupBarrier();
            }
            let err_m = sqrt(delta_m_num / (shared_vals[0] + FPM_EPS));
            if (err_h == err_h && abs(err_h) < 1e30) {
                last_finite_err_h = err_h;
            }
            shared_vals[tid] = local_max_delta_m;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = max(shared_vals[tid], shared_vals[tid + stride]);
                }
                workgroupBarrier();
            }
            let iter_max_delta_m = shared_vals[0];
            shared_vals[tid] = err_h;
            workgroupBarrier();
            for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    shared_vals[tid] = max(shared_vals[tid], shared_vals[tid + stride]);
                }
                workgroupBarrier();
            }

            let stop_err_h = shared_vals[0];
            let homeo_band = max(shape.epsilon, FPM_HOMEO_ALPHA_ERR_SCALE * alpha_h);
            let plateau_ratio = abs(stop_err_h - prev_err_h) / max(prev_err_h, shape.epsilon);
            let homeostatic_converged =
                iter + 1u >= FPM_HOMEO_MIN_ITERS
                && stop_err_h <= homeo_band
                && plateau_ratio <= FPM_HOMEO_PLATEAU_TOL;
            if (tid == 0u && (stop_err_h < shape.epsilon || homeostatic_converged)) {
                converged_flag_wg = 1u;
                if (!rescue_active) {
                    converged_before_rescue = true;
                }
            }
            workgroupBarrier();
            converged = converged_flag_wg != 0u;
            if (tid == 0u) {
                let d_curr = stop_err_h;
                let d_prev = last_delta;
                var recurrent_iter = iter;
                if ((enable_slot_coord && !ENABLE_FPM || model_a_memory_bootstrap) && iter > 0u) {
                    recurrent_iter = iter - 1u;
                }
                if (recurrent_iter > 0u && d_prev > 1e-12 && d_prev > shape.epsilon * 10.0) {
                    max_contractivity = max(max_contractivity, d_curr / d_prev);
                }
                last_delta = d_curr;
                if (!((enable_slot_coord && !ENABLE_FPM || model_a_memory_bootstrap) && iter == 0u)) {
                    max_delta_seen = max(max_delta_seen, d_curr);
                }
                max_m_delta_seen = max(max_m_delta_seen, iter_max_delta_m);
                max_a_delta_seen = max(max_a_delta_seen, iter_max_delta_a);
                if (stop_err_h > max_err_h_marker_seen) {
                    max_err_h_marker_seen = stop_err_h;
                    iter_of_max_err_h_seen = f32(iter);
                    token_of_max_err_h_seen = f32(t);
                }
                let attn_to_signal = attn_rms / max(solve_signal_rms_seen, 1e-6);
                if (attn_to_signal > max_attn_ratio_marker_seen) {
                    max_attn_ratio_marker_seen = attn_to_signal;
                    iter_of_max_attn_ratio_seen = f32(iter);
                    token_of_max_attn_ratio_seen = f32(t);
                }
                max_err_h_seen = max(max_err_h_seen, stop_err_h);
                max_err_m_seen = max(max_err_m_seen, err_m);
                max_z_seen = max(max_z_seen, local_gate);
                max_update_ratio_seen = max(max_update_ratio_seen, local_update_ratio);
                solve_pre_rms_seen = max(solve_pre_rms_seen, rms);
                solve_fh_rms_seen = max(solve_fh_rms_seen, fh_rms);
                solve_hprev_rms_seen = max(solve_hprev_rms_seen, hprev_rms);
                solve_nscale_abs_seen = max(solve_nscale_abs_seen, nscale_abs);
                solve_pre_to_hprev_seen =
                    max(solve_pre_to_hprev_seen, rms / max(hprev_rms, 1e-6));
                solve_fh_to_hprev_seen =
                    max(solve_fh_to_hprev_seen, fh_rms / max(hprev_rms, 1e-6));
                solve_attn_rms_seen = max(solve_attn_rms_seen, attn_rms);
                solve_attn_to_signal_seen = max(solve_attn_to_signal_seen, attn_to_signal);
                solve_attn_scale_seen = max(solve_attn_scale_seen, abs(slot_attn_scale));
                if (iter == 0u) {
                    iter0_err_h_seen = max(iter0_err_h_seen, stop_err_h);
                    iter0_attn_to_signal_seen = max(
                        iter0_attn_to_signal_seen,
                        attn_rms / max(solve_signal_rms_seen, 1e-6),
                    );
                    iter0_attn_scale_seen = max(iter0_attn_scale_seen, abs(slot_attn_scale));
                } else if (iter == 1u) {
                    iter1_err_h_seen = max(iter1_err_h_seen, stop_err_h);
                    iter1_attn_to_signal_seen = max(
                        iter1_attn_to_signal_seen,
                        attn_rms / max(solve_signal_rms_seen, 1e-6),
                    );
                    iter1_attn_scale_seen = max(iter1_attn_scale_seen, abs(slot_attn_scale));
                }
                token_max_m_delta = max(token_max_m_delta, iter_max_delta_m);
                token_max_a_delta = max(token_max_a_delta, iter_max_delta_a);
                if (rescue_active && !converged && iter == iter_limit) {
                    rescue_count_seen = rescue_count_seen + 1.0;
                }
            }
            prev_err_h = stop_err_h;
            if (converged && rescue_triggered && tid == 0u) {
                rescue_recovered = true;
            }
            iter = iter + 1u;
            workgroupBarrier();
        }
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 181.0;
        }
        if (tid == 0u) {
            total_iters_seen = total_iters_seen + iter;
            sum_slot_move_seen = sum_slot_move_seen + token_max_m_delta;
            exit_iter_sum = exit_iter_sum + f32(iter);
            let prev_err_h_finite = prev_err_h == prev_err_h && abs(prev_err_h) < 1e30;
            let exit_err_h = select(prev_err_h, last_finite_err_h, !prev_err_h_finite);
            if (exit_err_h == exit_err_h && abs(exit_err_h) < 1e30) {
                exit_err_h_sum = exit_err_h_sum + exit_err_h;
                exit_err_h_valid_sum = exit_err_h_valid_sum + 1.0;
            }
            var entropy = 0.0;
            for (var ms = 0u; ms < h_slots; ms = ms + 1u) {
                let w = slot_coord_weights[ms];
                entropy = entropy - w * log(max(w, 1e-12));
            }
            sum_self_assign_seen = sum_self_assign_seen + slot_coord_weights[slot_idx];
            sum_assign_entropy_seen = sum_assign_entropy_seen + entropy;
            if (slot_coord_weights[slot_idx] < FPM_DEAD_THRESHOLD) {
                dead_slot_seen = dead_slot_seen + 1.0;
            }
            if (max_z_seen > FPM_SAT_THRESHOLD) {
                write_saturation_seen = write_saturation_seen + 1.0;
            }
            if (rescue_recovered) {
                rescue_recovered_seen = rescue_recovered_seen + 1.0;
            }
            if (converged_before_rescue) {
                pre_rescue_converged_sum = pre_rescue_converged_sum + 1.0;
            }
            if (!converged) {
                failed_hits_seen = failed_hits_seen + 1u;
            }
        }
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 182.0;
        }
        workgroupBarrier();

        // h_currSSM: h_ssm = a * h_ssm + (1-a) * h*
        //   a[d] = sigmoid(-A_log[d]) — per-dim time constant, zero extra params
        //   state lives directly in h* space, no projections needed
        if (ENABLE_H_HIST && d_model == WG_SIZE * 2u) {
            let d0 = tid;
            let d1 = tid + WG_SIZE;
            let alog_off = aw_alog_base(d_model, h_slots) + slot_offset;
            let a0 = 1.0 / (1.0 + exp(AllWeights[alog_off + d0]));  // sigmoid(-A_log)
            let a1 = 1.0 / (1.0 + exp(AllWeights[alog_off + d1]));
            let h_star0 = H_curr[h_base + slot_offset + d0];
            let h_star1 = H_curr[h_base + slot_offset + d1];
            H_hist[h_base + slot_offset + d0] = a0 * h_hist0 + (1.0 - a0) * h_star0;
            H_hist[h_base + slot_offset + d1] = a1 * h_hist1 + (1.0 - a1) * h_star1;
        }
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 183.0;
        }
        workgroupBarrier();

        // M write removed: fpm_m_update.wgsl accumulates M += Σ k⊗v after the
        // full forward pass (once per chunk). The causal prepass already gave each
        // token access to all past k/v pairs via fpm_ctx without sequential M updates.
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 184.0;
        }
        workgroupBarrier();

        // HistCtx is NOT overwritten here: it retains the fpm_ctx written by
        // fpm_causal_attn_fwd and is read by fpm_retain_bwd_p1 during backward.
        if (debug_on && slot_idx == 0u && tid == 0u && t == 0u) {
            DebugLog[8] = 185.0;
        }
        workgroupBarrier();

        // Each token workgroup writes its own h* to H_next (parallel: no "last token only").
        var local_max_h = 0.0;
        for (var d = tid; d < d_model; d = d + WG_SIZE) {
            let h_val = H_curr[h_base + slot_offset + d];
            H_next[h_base_t + slot_offset + d] = h_val;
            local_max_h = max(local_max_h, abs(h_val));
        }
        shared_vals[tid] = local_max_h;
        workgroupBarrier();
        for (var stride = WG_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                shared_vals[tid] = max(shared_vals[tid], shared_vals[tid + stride]);
            }
            workgroupBarrier();
        }

    }  // end sequential token loop

    if (debug_on && slot_idx == 0u && tid == 0u) {
        DebugLog[8] = 201.0;
    }

    if (tid == 0u) {
        max_h_seen = max(max_h_seen, shared_vals[0]);
        let slot_base = 32u + slot_idx * 5u;
        DebugLog[slot_base + 0u] = max_delta_seen;
        DebugLog[slot_base + 1u] = f32(failed_hits_seen);
        DebugLog[slot_base + 2u] = f32(total_iters_seen);  // per-token: denominator=1
        DebugLog[slot_base + 3u] = max_contractivity;
        DebugLog[slot_base + 4u] = max_h_seen;
        DebugLog[256u + slot_idx * 2u] = max_delta_seen;
        DebugLog[256u + slot_idx * 2u + 1u] = max_m_delta_seen;
        let slot_obs_base = 320u + slot_idx * 3u;
        DebugLog[slot_obs_base + 0u] = sum_self_assign_seen;
        DebugLog[slot_obs_base + 1u] = sum_assign_entropy_seen;
        DebugLog[slot_obs_base + 2u] = sum_slot_move_seen;
        DebugLog[384u + slot_idx] = max_a_delta_seen;
        let slot_diag_base = 400u + slot_idx * 12u;
        DebugLog[slot_diag_base + 0u] = max_err_h_seen;
        DebugLog[slot_diag_base + 1u] = max_err_m_seen;
        DebugLog[slot_diag_base + 2u] = max_z_seen;
        DebugLog[slot_diag_base + 3u] = rescue_count_seen;
        DebugLog[slot_diag_base + 4u] = rescue_recovered_seen;
        DebugLog[slot_diag_base + 5u] = dead_slot_seen;
        DebugLog[slot_diag_base + 6u] = max_update_ratio_seen;
        DebugLog[slot_diag_base + 7u] = write_saturation_seen;
        let exit_err_h_den = max(1.0, exit_err_h_valid_sum);
        DebugLog[slot_diag_base + 8u] = exit_err_h_sum / exit_err_h_den;
        DebugLog[slot_diag_base + 9u] = exit_iter_sum;
        DebugLog[slot_diag_base + 10u] = rescue_entered_sum;
        DebugLog[slot_diag_base + 11u] = pre_rescue_converged_sum;
        let slot_read_base = 520u + slot_idx * 14u;
        DebugLog[slot_read_base + 0u] = max_memctx_rms_seen;
        DebugLog[slot_read_base + 1u] = max_memctx_to_signal_seen;
        if (debug_on && slot_idx == 0u) {
            DebugLog[8] = 901.0;
            DebugLog[9] = shape.epsilon;
            DebugLog[10] = f32(shape.token_count);
            DebugLog[11] = f32(h_slots);
            DebugLog[12] = solve_signal_rms_seen;
            DebugLog[13] = solve_pre_rms_seen;
            DebugLog[14] = solve_fh_rms_seen;
            DebugLog[15] = solve_hprev_rms_seen;
            DebugLog[16] = solve_nscale_abs_seen;
            DebugLog[17] = solve_pre_to_hprev_seen;
            DebugLog[18] = solve_fh_to_hprev_seen;
            DebugLog[19] = solve_attn_rms_seen;
            DebugLog[20] = solve_attn_to_signal_seen;
            DebugLog[21] = solve_attn_scale_seen;
            DebugLog[22] = iter0_err_h_seen;
            DebugLog[23] = iter1_err_h_seen;
            DebugLog[24] = iter0_attn_to_signal_seen;
            DebugLog[25] = iter1_attn_to_signal_seen;
            DebugLog[26] = iter0_attn_scale_seen;
            DebugLog[27] = iter1_attn_scale_seen;
            DebugLog[28] = iter_of_max_err_h_seen;
            DebugLog[29] = iter_of_max_attn_ratio_seen;
            DebugLog[30] = token_of_max_err_h_seen;
            DebugLog[31] = token_of_max_attn_ratio_seen;
        }
    }
}

// fpm_m_reduce_main removed: MState is now updated sequentially inside the forward shader.
