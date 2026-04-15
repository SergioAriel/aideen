// FPM causal-attention backward — P1 (gradient staging).
//
// Two entry points dispatched sequentially by gpu_deq.rs:
//
//   1. fpm_causal_bwd_gkgv_main  — anti-causal pass
//      Dispatch: (h_slots, batch * seq_len, 1), WG = (slot, s_abs)
//      Computes g_k_s = Σ_{t > s} score_{s,t} * g_pre_t
//              g_v_s = Σ_{t > s} (g_pre_t · k_s)  *  q_t
//      where score_{s,t} = v_s · q_t
//            g_pre_t = adj_v_t ⊙ (alpha_m − fpm_ctx_t² / alpha_m)
//
//   2. fpm_causal_bwd_gq_main   — causal pass
//      Dispatch: (h_slots, batch * seq_len, 1), WG = (slot, t_abs)
//      Computes g_q_t = Σ_{s < t} (g_pre_t · k_s)  *  v_s
//
// Stage-buf layout per (slot, t_abs), stride = 3 * d:
//   field 0: g_k[d]  (from anti-causal pass)
//   field 1: g_v[d]  (from anti-causal pass)
//   field 2: g_q[d]  (from causal pass)
//
// g_pre_t = dL/d(raw_t) where raw_t is the pre-tanh causal attention output.
// Recomputed on the fly from adj_v_buf (dL/dfpm_ctx) and HistCtx (fpm_ctx).
//
// Only d = WG_SIZE * 8 = 512 is supported.

struct FpmPassUniforms {
    d_model:    u32,
    h_slots:    u32,
    seq_len:    u32,
    batch_size: u32,
    fpm_stage:  u32,
    alpha_m:    f32,
    _p1:        u32,
    _p2:        u32,
}

@group(0) @binding(0) var<uniform>             params:    FpmPassUniforms;
@group(0) @binding(1) var<storage, read>       k_buf:     array<f32>;  // prepass k
@group(0) @binding(2) var<storage, read>       v_buf:     array<f32>;  // prepass v
@group(0) @binding(3) var<storage, read>       q_buf:     array<f32>;  // prepass q
@group(0) @binding(4) var<storage, read>       adj_v_buf: array<f32>;  // dL/dfpm_ctx  (slot-major)
@group(0) @binding(5) var<storage, read>       HistCtx:   array<f32>;  // fpm_ctx  (token-major)
@group(0) @binding(6) var<storage, read_write> stage_buf: array<f32>;  // output

const WG_SIZE: u32 = 64u;

// ── Shared memory ─────────────────────────────────────────────────────────────
// Used by both entry points; size chosen for d = 512.
var<workgroup> shared_ab:  array<f32, 512>;   // v_s / k_s / g_pre_t  (one of three, per entry)
var<workgroup> shared_cd:  array<f32, 512>;   // k_s (anti-causal entry only)
var<workgroup> shared_red: array<f32, 64>;

// ── Helpers ───────────────────────────────────────────────────────────────────
fn reduce64(lane: u32, val: f32) -> f32 {
    shared_red[lane] = val;
    workgroupBarrier();
    for (var s = WG_SIZE / 2u; s > 0u; s >>= 1u) {
        if (lane < s) { shared_red[lane] = shared_red[lane] + shared_red[lane + s]; }
        workgroupBarrier();
    }
    return shared_red[0];
}

fn stage_off3(slot: u32, t_abs: u32, field: u32, dim: u32, total_tokens: u32, d: u32) -> u32 {
    return (slot * total_tokens + t_abs) * 3u * d + field * d + dim;
}

// ── g_pre element-wise (no barrier, per-lane) ─────────────────────────────────
fn gpre_elem(alpha_m: f32, adj_v_val: f32, fpm_ctx_val: f32) -> f32 {
    let inv_a = 1.0 / max(alpha_m, 1e-6);
    return adj_v_val * (alpha_m - fpm_ctx_val * fpm_ctx_val * inv_a);
}

// ══════════════════════════════════════════════════════════════════════════════
//  Entry 1: anti-causal  →  g_k_s, g_v_s
// ══════════════════════════════════════════════════════════════════════════════
@compute
@workgroup_size(64, 1, 1)
fn fpm_causal_bwd_gkgv_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let lane  = lid.x;
    let slot  = wid.x;
    let s_abs = wid.y;   // source token index (acts as "s")
    let d = params.d_model;
    let h = params.h_slots;
    let total_tokens = params.batch_size * params.seq_len;

    if (slot >= h || s_abs >= total_tokens) { return; }
    if (d != WG_SIZE * 8u) { return; }

    let dims_per_lane = d / WG_SIZE;  // 8
    let b     = s_abs / params.seq_len;
    let s_seq = s_abs % params.seq_len;

    // ── Load v_s into shared_ab, k_s into shared_cd ───────────────────────────
    let kv_s_off = s_abs * h * d + slot * d;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let idx = lane * dims_per_lane + k;
        shared_ab[idx] = v_buf[kv_s_off + idx];
        shared_cd[idx] = k_buf[kv_s_off + idx];
    }
    workgroupBarrier();

    // ── Per-lane accumulators ─────────────────────────────────────────────────
    var accum_k: array<f32, 8>;
    var accum_v: array<f32, 8>;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) { accum_k[k] = 0.0; accum_v[k] = 0.0; }

    let alpha_m     = clamp(params.alpha_m, 0.01, 0.1);
    let chunk_start = b * params.seq_len;

    // ── Anti-causal loop: t = s+1 .. T-1 ─────────────────────────────────────
    for (var t_seq = s_seq + 1u; t_seq < params.seq_len; t_seq = t_seq + 1u) {
        let t_abs  = chunk_start + t_seq;
        let kv_off = t_abs * h * d + slot * d;

        // Load adj_v_t (slot-major) and fpm_ctx_t (token-major) for this lane.
        let adj_off  = (slot * total_tokens + t_abs) * d;
        let hist_off = t_abs * h * d + slot * d;

        var q_t_local:    array<f32, 8>;
        var gpre_t_local: array<f32, 8>;
        var partial_vq   = 0.0;
        var partial_gk   = 0.0;
        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            let idx    = lane * dims_per_lane + k;
            let q_val  = q_buf[kv_off + idx];
            let gp_val = gpre_elem(alpha_m, adj_v_buf[adj_off + idx], HistCtx[hist_off + idx]);
            q_t_local[k]    = q_val;
            gpre_t_local[k] = gp_val;
            partial_vq = partial_vq + shared_ab[idx] * q_val;    // v_s · q_t partial
            partial_gk = partial_gk + gp_val * shared_cd[idx];   // g_pre_t · k_s partial
        }

        // Reduction 1: score = v_s · q_t
        let score    = reduce64(lane, partial_vq);
        // Reduction 2: alpha_gk = g_pre_t · k_s
        let alpha_gk = reduce64(lane, partial_gk);

        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            accum_k[k] = accum_k[k] + score    * gpre_t_local[k];
            accum_v[k] = accum_v[k] + alpha_gk * q_t_local[k];
        }
    }

    // ── Write g_k_s and g_v_s to stage_buf ───────────────────────────────────
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let dim = lane * dims_per_lane + k;
        stage_buf[stage_off3(slot, s_abs, 0u, dim, total_tokens, d)] = accum_k[k];
        stage_buf[stage_off3(slot, s_abs, 1u, dim, total_tokens, d)] = accum_v[k];
    }
}

// ══════════════════════════════════════════════════════════════════════════════
//  Entry 2: causal  →  g_q_t
// ══════════════════════════════════════════════════════════════════════════════
@compute
@workgroup_size(64, 1, 1)
fn fpm_causal_bwd_gq_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let lane  = lid.x;
    let slot  = wid.x;
    let t_abs = wid.y;
    let d = params.d_model;
    let h = params.h_slots;
    let total_tokens = params.batch_size * params.seq_len;

    if (slot >= h || t_abs >= total_tokens) { return; }
    if (d != WG_SIZE * 8u) { return; }

    let dims_per_lane = d / WG_SIZE;  // 8
    let b     = t_abs / params.seq_len;
    let t_seq = t_abs % params.seq_len;
    let alpha_m = clamp(params.alpha_m, 0.01, 0.1);

    // ── Compute g_pre_t and load into shared_ab (for dot products) ─────────────
    let adj_off  = (slot * total_tokens + t_abs) * d;
    let hist_off = t_abs * h * d + slot * d;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let idx = lane * dims_per_lane + k;
        shared_ab[idx] = gpre_elem(alpha_m, adj_v_buf[adj_off + idx], HistCtx[hist_off + idx]);
    }
    workgroupBarrier();

    // ── Per-lane accumulator ──────────────────────────────────────────────────
    var accum_q: array<f32, 8>;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) { accum_q[k] = 0.0; }

    let chunk_start = b * params.seq_len;

    // ── Causal loop: s = 0 .. t-1 ────────────────────────────────────────────
    for (var s_seq = 0u; s_seq < t_seq; s_seq = s_seq + 1u) {
        let s_abs  = chunk_start + s_seq;
        let kv_off = s_abs * h * d + slot * d;

        // Compute partial beta = g_pre_t · k_s (k_s loaded per-lane)
        var partial = 0.0;
        var v_s_local: array<f32, 8>;
        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            let idx = lane * dims_per_lane + k;
            let ks_val = k_buf[kv_off + idx];
            let vs_val = v_buf[kv_off + idx];
            v_s_local[k] = vs_val;
            partial = partial + shared_ab[idx] * ks_val;
        }
        let beta = reduce64(lane, partial);

        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            accum_q[k] = accum_q[k] + beta * v_s_local[k];
        }
    }

    // ── Write g_q_t to stage_buf ──────────────────────────────────────────────
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let dim = lane * dims_per_lane + k;
        stage_buf[stage_off3(slot, t_abs, 2u, dim, total_tokens, d)] = accum_q[k];
    }
}
