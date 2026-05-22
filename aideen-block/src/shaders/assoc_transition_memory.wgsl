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
    fpm_read_gate_min: f32,
    segment_len: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> shape: RunUniforms;
@group(0) @binding(1) var<storage, read> S_in: array<f32>;
@group(0) @binding(2) var<storage, read> H_next: array<f32>;
@group(0) @binding(3) var<storage, read_write> TransitionMem: array<f32>;
@group(0) @binding(4) var<storage, read_write> TransitionHint: array<f32>;
@group(0) @binding(5) var<storage, read_write> TransitionDebug: array<f32>;

override ENABLE_ASSOC_TRANSITION_MEMORY: bool = false;
override ASSOC_TRANSITION_BANKS: u32 = 1u;
override ASSOC_TRANSITION_READ_MIX: f32 = 1.0;
override ASSOC_TRANSITION_WRITE_MASS: f32 = 0.25;

const WG_SIZE: u32 = 256u;

fn safe_norm(x: f32) -> f32 {
    return select(0.0, x, (x == x) && abs(x) < 3.3e38);
}

fn state_base(batch_idx: u32, token_idx: u32) -> u32 {
    return (batch_idx * shape.seq_len + token_idx) * shape.h_slots * shape.d_model;
}

fn pooled_token_base(batch_idx: u32, token_idx: u32) -> u32 {
    return (batch_idx * shape.seq_len + token_idx) * shape.d_model;
}

fn mem_slot_stride() -> u32 {
    return ASSOC_TRANSITION_BANKS * (2u * shape.d_model + 1u);
}

fn mem_bank_base(batch_idx: u32, slot_idx: u32, bank_idx: u32) -> u32 {
    return (batch_idx * shape.h_slots + slot_idx) * mem_slot_stride()
        + bank_idx * (2u * shape.d_model + 1u);
}

fn debug_base(batch_idx: u32, token_idx: u32, slot_idx: u32) -> u32 {
    return ((batch_idx * shape.seq_len + token_idx) * shape.h_slots + slot_idx) * 4u;
}

@compute @workgroup_size(256, 1, 1)
fn assoc_transition_write_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!ENABLE_ASSOC_TRANSITION_MEMORY) {
        return;
    }
    let d = gid.x;
    let slot_idx = gid.y;
    let batch_token = gid.z;
    let batch_idx = batch_token / max(shape.token_count, 1u);
    let token_local = batch_token - batch_idx * max(shape.token_count, 1u);
    let token_idx = shape.token_start + token_local;
    if (batch_idx >= shape.batch_size || token_local >= shape.token_count || token_idx >= shape.seq_len || slot_idx >= shape.h_slots || d >= shape.d_model) {
        return;
    }

    let h_base = state_base(batch_idx, token_idx) + slot_idx * shape.d_model;
    let prev_token = select(token_idx, token_idx - 1u, token_idx > 0u);
    let prev_base = state_base(batch_idx, prev_token) + slot_idx * shape.d_model;
    let x_base = pooled_token_base(batch_idx, token_idx);

    let h_now = safe_norm(H_next[h_base + d]);
    let h_prev = select(0.0, safe_norm(H_next[prev_base + d]), token_idx > 0u);
    let x_now = safe_norm(S_in[x_base + d]);
    let key = 0.5 * (h_prev + x_now);
    let value = 0.5 * h_now + 0.5 * (h_now - h_prev);

    let bank_idx = token_idx % ASSOC_TRANSITION_BANKS;
    let bank_base = mem_bank_base(batch_idx, slot_idx, bank_idx);
    let mass = ASSOC_TRANSITION_WRITE_MASS;
    TransitionMem[bank_base + d] = (1.0 - mass) * TransitionMem[bank_base + d] + mass * key;
    TransitionMem[bank_base + shape.d_model + d] =
        (1.0 - mass) * TransitionMem[bank_base + shape.d_model + d] + mass * value;

    if (d == 0u) {
        let usage_idx = bank_base + 2u * shape.d_model;
        TransitionMem[usage_idx] = min(1.0, TransitionMem[usage_idx] + mass);
        let dbg = debug_base(batch_idx, token_idx, slot_idx);
        TransitionDebug[dbg + 2u] = mass;
    }
}

@compute @workgroup_size(256, 1, 1)
fn assoc_transition_read_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!ENABLE_ASSOC_TRANSITION_MEMORY) {
        return;
    }
    let d = gid.x;
    let slot_idx = gid.y;
    let batch_token = gid.z;
    let batch_idx = batch_token / max(shape.token_count, 1u);
    let token_local = batch_token - batch_idx * max(shape.token_count, 1u);
    let token_idx = shape.token_start + token_local;
    if (batch_idx >= shape.batch_size || token_local >= shape.token_count || token_idx >= shape.seq_len || slot_idx >= shape.h_slots || d >= shape.d_model) {
        return;
    }

    let prev_token = select(token_idx, token_idx - 1u, token_idx > 0u);
    let prev_base = state_base(batch_idx, prev_token) + slot_idx * shape.d_model;
    let x_base = pooled_token_base(batch_idx, token_idx);
    let q_d = 0.5 * (select(0.0, safe_norm(H_next[prev_base + d]), token_idx > 0u) + safe_norm(S_in[x_base + d]));

    var best_bank = 0u;
    var best_score = -3.4e38;
    for (var bank = 0u; bank < ASSOC_TRANSITION_BANKS; bank = bank + 1u) {
        let bank_base = mem_bank_base(batch_idx, slot_idx, bank);
        var dot = 0.0;
        var q_sq = 0.0;
        var k_sq = 0.0;
        for (var j = 0u; j < shape.d_model; j = j + 1u) {
            let h_prev_j = select(0.0, safe_norm(H_next[prev_base + j]), token_idx > 0u);
            let q_j = 0.5 * (h_prev_j + safe_norm(S_in[x_base + j]));
            let k_j = safe_norm(TransitionMem[bank_base + j]);
            dot = dot + q_j * k_j;
            q_sq = q_sq + q_j * q_j;
            k_sq = k_sq + k_j * k_j;
        }
        let usage = safe_norm(TransitionMem[bank_base + 2u * shape.d_model]);
        let score = dot / max(sqrt(q_sq * k_sq), 1.0e-6) + 0.05 * usage;
        if (score > best_score) {
            best_score = score;
            best_bank = bank;
        }
    }

    let selected_base = mem_bank_base(batch_idx, slot_idx, best_bank);
    let out_base = state_base(batch_idx, token_idx) + slot_idx * shape.d_model;
    let hint = ASSOC_TRANSITION_READ_MIX * safe_norm(TransitionMem[selected_base + shape.d_model + d]);
    TransitionHint[out_base + d] = hint;

    if (d == 0u) {
        let dbg = debug_base(batch_idx, token_idx, slot_idx);
        TransitionDebug[dbg + 0u] = best_score;
        TransitionDebug[dbg + 1u] = f32(best_bank);
        TransitionDebug[dbg + 3u] = safe_norm(TransitionMem[selected_base + 2u * shape.d_model]);
    }

    _ = q_d;
}
