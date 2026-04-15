// FPM M-state update: accumulate outer-product writes into M for chunk carry.
//
// After the main forward pass is done, update M for the next chunk:
//   M_end[slot][row, col] += Σ_{t=0}^{T-1} k_t[row] * v_t[col]
//
// k_buf / v_buf come from fpm_prepass (same as used by the causal attn shader).
// This kernel only runs when fpm_stage >= 5 (cross-chunk M persistence).
//
// Dispatch: (h_slots * d_model, batch_size, 1)
// Each WG handles one (slot, row) pair and one batch index.
// WG_SIZE = 64; each lane handles d/64 = 8 columns.
//
// No shared memory or barriers needed — each WG writes independent (row, *) slices.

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

@group(0) @binding(0) var<uniform>             params:  FpmPassUniforms;
@group(0) @binding(1) var<storage, read>       k_buf:   array<f32>;  // from fpm_prepass
@group(0) @binding(2) var<storage, read>       v_buf:   array<f32>;  // from fpm_prepass
@group(0) @binding(3) var<storage, read_write> MState:  array<f32>;  // M per (batch,slot)

const WG_SIZE: u32 = 64u;

@compute
@workgroup_size(64, 1, 1)
fn fpm_m_update_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let lane     = lid.x;
    let slot_row = wid.x;   // in [0, h_slots * d_model)
    let b        = wid.y;   // batch index
    let d = params.d_model;
    let h = params.h_slots;

    if (params.fpm_stage < 5u) { return; }
    if (slot_row >= h * d) { return; }
    if (b >= params.batch_size) { return; }
    if (d != WG_SIZE * 8u) { return; }   // only d=512 supported

    let dims_per_lane = d / WG_SIZE;  // = 8

    let slot = slot_row / d;
    let row  = slot_row % d;

    // ── Accumulate Σ_t k_t[row] * v_t[:] ────────────────────────────────────
    var accum: array<f32, 8>;
    for (var c = 0u; c < dims_per_lane; c = c + 1u) { accum[c] = 0.0; }

    let chunk_start = b * params.seq_len;
    for (var t = 0u; t < params.seq_len; t = t + 1u) {
        let t_abs  = chunk_start + t;
        let kv_off = t_abs * h * d + slot * d;

        // k_t[row]: same for all lanes in this WG (broadcast via L1 cache).
        let k_val = k_buf[kv_off + row];

        // Each lane handles its columns of v_t.
        for (var c = 0u; c < dims_per_lane; c = c + 1u) {
            let col = lane * dims_per_lane + c;
            accum[c] = accum[c] + k_val * v_buf[kv_off + col];
        }
    }

    // ── Write accumulated delta into M_end ────────────────────────────────────
    // MState layout: [(b * h_slots + slot) * d * d + row * d + col]
    let m_row_off = (b * h + slot) * d * d + row * d;
    for (var c = 0u; c < dims_per_lane; c = c + 1u) {
        let col = lane * dims_per_lane + c;
        MState[m_row_off + col] = MState[m_row_off + col] + accum[c];
    }
}
