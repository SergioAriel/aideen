// FPM causal linear attention (forward).
//
// Computes fpm_ctx_t for each (slot, token) in parallel:
//   raw_t = M_in * q_t  [only if fpm_stage >= 5]
//          + Σ_{s < t_seq} (v_s · q_t) * k_s
//   fpm_ctx_t = tanh(raw_t) * (signal_rms * alpha_m / raw_rms)
//
// This gives the same intra-chunk associative recall as sequential M updates
// (M_t = M_{t-1} + k_{t-1}⊗v_{t-1}) but is fully parallel — no token loop.
//
// Output written to HistCtx at t_abs * (h*d) + slot * d + dim.
// The main forward reads from HistCtx before Picard, then overwrites with
// c = 0.5*(h* + signal) after Picard for use by the backward pass.
//
// Dispatch: (h_slots, batch_size * seq_len, 1)
// WG_SIZE = 64, dims_per_lane = d / 64 = 8   (only d = 512 supported)

struct FpmPassUniforms {
    d_model:    u32,
    h_slots:    u32,
    seq_len:    u32,
    batch_size: u32,
    fpm_stage:  u32,
    alpha_m:    f32,   // fpm_alpha_m, clamped to [0.01, 0.1] here
    _p1:        u32,
    _p2:        u32,
}

@group(0) @binding(0) var<uniform>             params:  FpmPassUniforms;
@group(0) @binding(1) var<storage, read>       k_buf:   array<f32>;  // prepass k
@group(0) @binding(2) var<storage, read>       v_buf:   array<f32>;  // prepass v
@group(0) @binding(3) var<storage, read>       q_buf:   array<f32>;  // prepass q
@group(0) @binding(4) var<storage, read>       Scratch: array<f32>;  // per-token signals
@group(0) @binding(5) var<storage, read>       MState:  array<f32>;  // M_in (stage >= 5)
@group(0) @binding(6) var<storage, read_write> HistCtx: array<f32>;  // output fpm_ctx

const WG_SIZE: u32 = 64u;

var<workgroup> shared_q:   array<f32, 512>;  // q_t cached for full chunk pass
var<workgroup> shared_red: array<f32, 64>;   // parallel reduction scratch

// ── Helpers ───────────────────────────────────────────────────────────────────
fn reduce_sum_64(lane: u32, val: f32) -> f32 {
    shared_red[lane] = val;
    workgroupBarrier();
    for (var stride = WG_SIZE / 2u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            shared_red[lane] = shared_red[lane] + shared_red[lane + stride];
        }
        workgroupBarrier();
    }
    return shared_red[0];
}

@compute
@workgroup_size(64, 1, 1)
fn fpm_causal_attn_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let lane  = lid.x;
    let slot  = wid.x;
    let t_abs = wid.y;
    let d = params.d_model;
    let h = params.h_slots;

    if (slot >= h) { return; }
    if (t_abs >= params.batch_size * params.seq_len) { return; }
    if (d != WG_SIZE * 8u) { return; }  // only d=512 supported

    let dims_per_lane = d / WG_SIZE;   // = 8 for d=512

    // Batch index and in-chunk token position.
    let b     = t_abs / params.seq_len;
    let t_seq = t_abs % params.seq_len;

    // ── Load q_t into shared memory ──────────────────────────────────────────
    let q_off = t_abs * h * d + slot * d;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        shared_q[lane * dims_per_lane + k] = q_buf[q_off + lane * dims_per_lane + k];
    }
    workgroupBarrier();

    // ── Accumulator (per-lane dims) ───────────────────────────────────────────
    var accum: array<f32, 8>;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) { accum[k] = 0.0; }

    // ── M_in × q_t (cross-chunk carry, stage >= 5) ───────────────────────────
    if (params.fpm_stage >= 5u) {
        let m_off = (b * h + slot) * d * d;
        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            let row = lane * dims_per_lane + k;
            var dot = 0.0;
            for (var j = 0u; j < d; j = j + 1u) {
                dot = dot + MState[m_off + row * d + j] * shared_q[j];
            }
            accum[k] = accum[k] + dot;
        }
    }

    // ── Causal sum: Σ_{s < t_seq} (v_s · q_t) * k_s ─────────────────────────
    // v_s is read directly from global (no shared copy needed for v).
    // Only a reduction over the dot-product partial sums requires barriers.
    let chunk_start = b * params.seq_len;
    for (var s = 0u; s < t_seq; s = s + 1u) {
        let s_abs = chunk_start + s;
        let kv_off = s_abs * h * d + slot * d;

        // Partial dot product for this lane's dims.
        var partial = 0.0;
        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            let idx = lane * dims_per_lane + k;
            partial = partial + v_buf[kv_off + idx] * shared_q[idx];
        }

        let score = reduce_sum_64(lane, partial);

        // Weighted accumulation: raw_t += score * k_s
        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            accum[k] = accum[k] + score * k_buf[kv_off + lane * dims_per_lane + k];
        }
    }

    // ── Signal RMS (for output scaling) ──────────────────────────────────────
    // scratch_stride = h*d*3 + h*h; signal for this slot at offset slot*d.
    let scratch_stride = h * d * 3u + h * h;
    let signal_base    = t_abs * scratch_stride + slot * d;
    var sig_sq = 0.0;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let sv = Scratch[signal_base + lane * dims_per_lane + k];
        sig_sq = sig_sq + sv * sv;
    }
    let signal_rms = sqrt(reduce_sum_64(lane, sig_sq) / f32(d) + 1e-6);

    // ── Result RMS ────────────────────────────────────────────────────────────
    var res_sq = 0.0;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        res_sq = res_sq + accum[k] * accum[k];
    }
    let result_rms = sqrt(reduce_sum_64(lane, res_sq) / f32(d) + 1e-6);

    // ── Scale and write fpm_ctx ───────────────────────────────────────────────
    // Target: fpm_ctx ≈ alpha_m fraction of signal RMS (same convention as the
    // original inline M-read code in deq_slot_attn_unified_clean.wgsl).
    let alpha_m = clamp(params.alpha_m, 0.01, 0.1);
    let scale   = signal_rms * alpha_m / max(result_rms, 1e-6);

    // HistCtx layout: [t_abs * (h * d) + slot * d + dim]
    let hist_off = t_abs * h * d + slot * d;
    for (var k = 0u; k < dims_per_lane; k = k + 1u) {
        let dim = lane * dims_per_lane + k;
        HistCtx[hist_off + dim] = tanh(accum[k]) * scale;
    }
}
