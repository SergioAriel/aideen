// FPM causal-attention backward — P2 (weight gradient accumulation + apply).
//
// Dispatch: (h_slots, d_model, 1)
// Each workgroup owns one (slot, dim_row) pair and accumulates the gradient
// for that output-dimension row of W_delta, W_v, W_q across all tokens.
//
// Weight updates (written once per element, no cross-WG conflicts):
//   dW_delta[slot, dim_row, j] += g_k[dim_row] * (1 − k[dim_row]²) * signal[j]
//   dW_v   [slot, dim_row, j] += g_v[dim_row] * (1 − v[dim_row]²) * signal[j]
//   dW_q   [slot, dim_row, j] += g_q[dim_row] * (1 − q[dim_row]²) * signal[j]
//   db_delta[dim_row]         += g_k[dim_row] * (1 − k[dim_row]²)   [slot 0 only, ×h]
//
// g_k, g_v, g_q come from stage_buf (written by P1).
// k, v, q  come from k/v/q buffers (from fpm_prepass).
// signal comes from Scratch.
//
// No shared-memory barriers needed — each thread owns disjoint j-ranges.
// Only d = WG_SIZE * 8 = 512 is supported.

struct FpmBwdUniforms {
    d_model:         u32,
    h_slots:         u32,
    lr:              f32,
    grad_scale:      f32,
    ternary_flag:    u32,
    weight_decay:    f32,
    seq_len:         u32,
    damping:         f32,
    residual_alpha:  f32,
    grad_accum_mode: u32,
    n_accum:         u32,
    n_total_weights: u32,
    batch_size:      u32,
    apply_accum:     u32,
    _pad0:           u32,
}

@group(0) @binding(0) var<uniform>             params:    FpmBwdUniforms;
@group(0) @binding(1) var<storage, read>       k_buf:     array<f32>;   // prepass k
@group(0) @binding(2) var<storage, read>       v_buf:     array<f32>;   // prepass v
@group(0) @binding(3) var<storage, read>       q_buf:     array<f32>;   // prepass q
@group(0) @binding(4) var<storage, read>       Scratch:   array<f32>;   // per-token signals
@group(0) @binding(5) var<storage, read>       stage_buf: array<f32>;   // g_k, g_v, g_q (from P1)
@group(1) @binding(0) var<storage, read_write> AllGradients: array<f32>;
@group(1) @binding(1) var<storage, read_write> AllWeights:   array<f32>;

// ── Weight-layout helpers (must match fpm_prepass.wgsl) ───────────────────────
fn aw_wq_base(d: u32, h: u32) -> u32 { return 0u; }
fn aw_wk_base(d: u32, h: u32) -> u32 { return h * d * d + h * d; }
fn aw_wv_base(d: u32, h: u32) -> u32 { return aw_wk_base(d, h) + h * d * d + h * d; }
fn aw_wo_base(d: u32, h: u32) -> u32 { return aw_wv_base(d, h) + h * d * d; }
fn aw_win_base(d: u32, h: u32) -> u32 { return aw_wo_base(d, h) + h * d * d; }
fn aw_wx_base(d: u32, h: u32) -> u32 { return aw_win_base(d, h) + h * d * d; }
fn aw_wout_base(d: u32, h: u32) -> u32 { return aw_wx_base(d, h) + d * d; }
fn aw_alog_base(d: u32, h: u32) -> u32 { return aw_wout_base(d, h) + d * d; }
fn aw_nscale_base(d: u32, h: u32) -> u32 { return aw_alog_base(d, h) + h * d; }
fn aw_hist_base(d: u32, h: u32) -> u32 { return aw_nscale_base(d, h) + d; }

fn hist_gate_base(d: u32, h: u32) -> u32 { return d * d + 2u * h * d; }
fn slot_anchor_base(d: u32, h: u32) -> u32 { return hist_gate_base(d, h) + h; }
fn hist_delta_base(d: u32, h: u32) -> u32 { return slot_anchor_base(d, h) + h * d; }
fn hist_delta_bias_base(d: u32, h: u32) -> u32 { return hist_delta_base(d, h) + h * d * d; }

// stage_buf layout: stride 3*d per (slot, t_abs)
fn stage3_off(slot: u32, t_abs: u32, field: u32, dim: u32, total_tokens: u32, d: u32) -> u32 {
    return (slot * total_tokens + t_abs) * 3u * d + field * d + dim;
}

const WG_SIZE: u32 = 64u;

@compute
@workgroup_size(64, 1, 1)
fn fpm_causal_bwd_weights_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let lane    = lid.x;
    let slot    = wid.x;
    let dim_row = wid.y;
    let d = params.d_model;
    let h = params.h_slots;

    if (slot >= h || dim_row >= d) { return; }
    if (d != WG_SIZE * 8u) { return; }

    let dims_per_lane = d / WG_SIZE;  // 8
    let total_tokens  = params.batch_size * params.seq_len;
    let n_norm        = max(1.0, f32(total_tokens));
    let lr_s          = params.lr * params.grad_scale;
    let clip          = 0.5;

    let hist_base = aw_hist_base(d, h);
    let wd_base   = hist_base + hist_delta_base(d, h) + slot * d * d;
    let bd_idx    = hist_base + hist_delta_bias_base(d, h) + dim_row;
    let wv_base   = aw_wv_base(d, h) + slot * d * d;
    let wq_base   = aw_wq_base(d, h) + slot * d * d;

    // scratch_stride = h*d*3 + h*h (must match deq_slot_attn_unified_clean.wgsl)
    let scratch_stride = h * d * 3u + h * h;

    // ── Per-thread accumulator arrays (register-local, no barriers needed) ────
    // Thread `lane` owns j-values: lane, lane+64, ..., lane+448 (8 values).
    var acc_wd: array<f32, 8>;   // dW_delta[dim_row, j]
    var acc_wv: array<f32, 8>;   // dW_v[dim_row, j]
    var acc_wq: array<f32, 8>;   // dW_q[dim_row, j]
    var acc_bd = 0.0;             // db_delta[dim_row]

    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        acc_wd[k] = 0.0; acc_wv[k] = 0.0; acc_wq[k] = 0.0;
    }

    // ── Token loop ─────────────────────────────────────────────────────────────
    for (var b = 0u; b < params.batch_size; b = b + 1u) {
        for (var t = 0u; t < params.seq_len; t = t + 1u) {
            let t_abs  = b * params.seq_len + t;
            let kv_off = t_abs * h * d + slot * d;

            // Read staged gradients for this (slot, t_abs, dim_row).
            let g_k_row = stage_buf[stage3_off(slot, t_abs, 0u, dim_row, total_tokens, d)];
            let g_v_row = stage_buf[stage3_off(slot, t_abs, 1u, dim_row, total_tokens, d)];
            let g_q_row = stage_buf[stage3_off(slot, t_abs, 2u, dim_row, total_tokens, d)];

            // Tanh derivatives: 1 − tanh²(pre) = 1 − activation²
            let k_dr = k_buf[kv_off + dim_row];
            let v_dr = v_buf[kv_off + dim_row];
            let q_dr = q_buf[kv_off + dim_row];

            let gpre_k = g_k_row * (1.0 - k_dr * k_dr);
            let gpre_v = g_v_row * (1.0 - v_dr * v_dr);
            let gpre_q = g_q_row * (1.0 - q_dr * q_dr);

            acc_bd = acc_bd + gpre_k;

            // Each thread handles its own 8 j-values (signal inner dim).
            let sig_base = t_abs * scratch_stride + slot * d;
            for (var k = 0u; k < dims_per_lane; k = k + 1u) {
                let j       = lane + k * WG_SIZE;  // j = lane, lane+64, ..., lane+448
                let sig_j   = Scratch[sig_base + j];
                acc_wd[k] = acc_wd[k] + gpre_k * sig_j;
                acc_wv[k] = acc_wv[k] + gpre_v * sig_j;
                acc_wq[k] = acc_wq[k] + gpre_q * sig_j;
            }
        }
    }

    // ── Write weight gradients ─────────────────────────────────────────────────
    // Each thread writes its 8 j-values for each weight matrix.
    // No cross-WG conflicts: dim_row is unique to this WG; slot is unique within each matrix.
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let j = lane + k * WG_SIZE;
        let wd_off = wd_base + dim_row * d + j;
        let wv_off = wv_base + dim_row * d + j;
        let wq_off = wq_base + dim_row * d + j;

        if (params.grad_accum_mode == 1u) {
            AllGradients[wd_off] = AllGradients[wd_off] + lr_s * acc_wd[k] / n_norm;
            AllGradients[wv_off] = AllGradients[wv_off] + lr_s * acc_wv[k] / n_norm;
            AllGradients[wq_off] = AllGradients[wq_off] + lr_s * acc_wq[k] / n_norm;
        } else {
            AllWeights[wd_off] = AllWeights[wd_off] - clamp(lr_s * acc_wd[k] / n_norm, -clip, clip);
            AllWeights[wv_off] = AllWeights[wv_off] - clamp(lr_s * acc_wv[k] / n_norm, -clip, clip);
            AllWeights[wq_off] = AllWeights[wq_off] - clamp(lr_s * acc_wq[k] / n_norm, -clip, clip);
        }
    }

    // b_delta: shared across all slots (no slot offset in layout).
    // Only slot 0 writes; multiply by h_slots to recover full gradient.
    if (slot == 0u) {
        let bd_full = lr_s * acc_bd * f32(h) / n_norm;
        if (params.grad_accum_mode == 1u) {
            AllGradients[bd_idx] = AllGradients[bd_idx] + bd_full;
        } else {
            AllWeights[bd_idx] = AllWeights[bd_idx] - clamp(bd_full, -clip, clip);
        }
    }
}
