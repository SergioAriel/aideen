// FPM pre-pass: compute k_t, v_t, q_t from signal for all (slot, token) in parallel.
//
// Dispatch: (h_slots, batch_size * seq_len, 1)
// WG_SIZE = 64, dims_per_lane = d / 64
//
// k_t = tanh(W_delta * signal_t + b_delta)  [key:   hist_delta weights]
// v_t = tanh(W_v    * signal_t)              [value: aw_wv_base weights]
// q_t = tanh(W_q    * signal_t)              [query: aw_wq_base weights]
//
// Output layout: out_buf[t_abs * h * d + slot * d + dim]
// This matches fpm_m_off(t_abs, slot, d, h) used throughout the FPM backward.

struct FpmPassUniforms {
    d_model:    u32,
    h_slots:    u32,
    seq_len:    u32,
    batch_size: u32,
    fpm_stage:  u32,
    alpha_m:    f32,   // unused by prepass; kept for uniform-layout parity
    _p1:        u32,
    _p2:        u32,
}

@group(0) @binding(0) var<uniform>          params: FpmPassUniforms;
@group(0) @binding(1) var<storage, read>    Scratch: array<f32>;
@group(0) @binding(2) var<storage, read>    AllWeights: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> q_buf: array<f32>;

// ── Weight layout helpers (must match deq_slot_attn_unified_clean.wgsl) ──────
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

const WG_SIZE: u32 = 64u;

var<workgroup> shared_s:   array<f32, 512>;  // signal for this token
var<workgroup> shared_red: array<f32, 64>;

@compute
@workgroup_size(64, 1, 1)
fn fpm_prepass_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane  = lid.x;
    let slot  = wid.x;
    let t_abs = wid.y;
    let d = params.d_model;
    let h = params.h_slots;
    if (slot >= h) { return; }
    if (t_abs >= params.batch_size * params.seq_len) { return; }
    // Only meaningful for d = 512 (WG_SIZE * 8), same gate as forward.
    if (d != WG_SIZE * 8u) { return; }

    let dims_per_lane = d / WG_SIZE;   // = 8 for d=512

    // Scratch layout from forward: scratch_stride = h*d*3 + h*h
    let scratch_stride = h * d * 3u + h * h;
    let signal_off = t_abs * scratch_stride + slot * d;

    // Load signal into shared memory.
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        shared_s[lane * dims_per_lane + k] = Scratch[signal_off + lane * dims_per_lane + k];
    }
    workgroupBarrier();

    let hist_base  = aw_hist_base(d, h);
    let wd_base    = hist_base + hist_delta_base(d, h) + slot * d * d;
    let bd_base    = hist_base + hist_delta_bias_base(d, h);
    let wv_base    = aw_wv_base(d, h) + slot * d * d;
    let wq_base    = aw_wq_base(d, h) + slot * d * d;
    let out_off    = t_abs * h * d + slot * d;

    // Compute k, v, q via GEMV over shared signal.
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let dim = lane * dims_per_lane + k;

        var acc_k = AllWeights[bd_base + dim];  // bias for W_delta
        var acc_v = 0.0;
        var acc_q = 0.0;
        for (var j = 0u; j < d; j = j + 1u) {
            let s_j = shared_s[j];
            acc_k = acc_k + AllWeights[wd_base + dim * d + j] * s_j;
            acc_v = acc_v + AllWeights[wv_base + dim * d + j] * s_j;
            acc_q = acc_q + AllWeights[wq_base + dim * d + j] * s_j;
        }
        k_buf[out_off + dim] = tanh(acc_k);
        v_buf[out_off + dim] = tanh(acc_v);
        q_buf[out_off + dim] = tanh(acc_q);
    }
}
