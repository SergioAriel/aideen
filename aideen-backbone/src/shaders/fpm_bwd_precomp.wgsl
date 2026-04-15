// FPM backward precomputation — runs once per chunk before P1.
//
// Dispatch: (h_slots, 1, 1)  — one workgroup per slot, WG_SIZE=64.
//
// dm_const = tbptt_carry[slot] / T is the same for every token in the chunk.
// g_m_inner_base[slot, dim] = dm_const[dim] + (W_out^T × dm_const)[dim]
//
// This is the W_out backward contribution to g_m_inner, precomputed once
// instead of 512 times (once per token) inside P1.
//
// W_out access pattern here: for fixed dim, iterate over row with stride d
// (column-major). By computing it once we pay this cost only for 4 workgroups
// instead of 2048.

struct FpmBwdUniforms {
    d_model: u32,
    h_slots: u32,
    lr: f32,
    grad_scale: f32,
    ternary_flag: u32,
    weight_decay: f32,
    seq_len: u32,
    damping: f32,
    residual_alpha: f32,
    grad_accum_mode: u32,
    n_accum: u32,
    n_total_weights: u32,
    batch_size: u32,
    apply_accum: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform>        params: FpmBwdUniforms;
@group(0) @binding(1) var<storage, read>  tbptt_carry_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> fpm_precomp_buf: array<f32>;
@group(1) @binding(0) var<storage, read>  AllWeights: array<f32>;

fn aw_wx_base(d: u32, h: u32) -> u32 {
    // wq: h*d*d + h*d
    // wk: + h*d*d + h*d
    // wv: + h*d*d
    // wo: + h*d*d
    // win: + h*d*d
    // wx: after win
    return 5u * h * d * d + 2u * h * d;
}
fn aw_wout_base(d: u32, h: u32) -> u32 {
    return aw_wx_base(d, h) + d * d;
}

const WG_SIZE: u32 = 64u;

var<workgroup> shared_dm: array<f32, 512>;
var<workgroup> shared_red: array<f32, 64>;

fn reduce_sum(lane: u32, v: f32) -> f32 {
    shared_red[lane] = v;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            shared_red[lane] = shared_red[lane] + shared_red[lane + stride];
        }
        workgroupBarrier();
    }
    return shared_red[0];
}

@compute
@workgroup_size(64, 1, 1)
fn fpm_bwd_precomp_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x;
    let slot = wid.x;
    let d = params.d_model;
    let h = params.h_slots;
    if (slot >= h) { return; }

    let dims_per_lane = d / WG_SIZE;
    let inv_T = 1.0 / max(1.0, f32(params.seq_len));
    let wout_base = aw_wout_base(d, h);

    // One batch only — batch_size=1 in the sequential model.
    // If batch_size > 1, each batch has its own tbptt_carry; precomp_buf is indexed by (b, slot).
    for (var b = 0u; b < params.batch_size; b = b + 1u) {
        let carry_base = (b * h + slot) * d;

        // Load dm_const into shared memory for efficient column access.
        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            let dim = lane * dims_per_lane + k;
            shared_dm[dim] = tbptt_carry_buf[carry_base + dim] * inv_T;
        }
        workgroupBarrier();

        // g_m_inner_base[dim] = dm_const[dim] + sum_row(W_out[row, dim] * dm_const[row])
        // W_out stored row-major: AllWeights[wout_base + row * d + dim]
        // For fixed dim, access is strided by d — unavoidable with row-major storage.
        // Paying this cost once (4 WGs) instead of 2048 (per-token).
        for (var k = 0u; k < dims_per_lane; k = k + 1u) {
            let dim = lane * dims_per_lane + k;
            var acc = shared_dm[dim];
            for (var row = 0u; row < d; row = row + 1u) {
                acc = acc + AllWeights[wout_base + row * d + dim] * shared_dm[row];
            }
            // precomp_buf layout: [batch, h_slots, d]
            fpm_precomp_buf[(b * h + slot) * d + dim] = acc;
        }
        workgroupBarrier();
    }
}
