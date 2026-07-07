struct Shape { batch_size: u32, seq_len: u32, d_model: u32, _pad0: u32 };
@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;

fn n3() -> u32 { return shape.batch_size * shape.seq_len * shape.d_model; }
fn nd2() -> u32 { return shape.d_model * shape.d_model; }
fn input_proposal_base() -> u32 { return 0u; }
fn input_x_base() -> u32 { return n3(); }

fn w_norm_p_base() -> u32 { return 0u; }
fn w_norm_x_base() -> u32 { return w_norm_p_base() + shape.d_model; }
fn w_p_proj_base() -> u32 { return w_norm_x_base() + shape.d_model; }
fn w_x_proj_base() -> u32 { return w_p_proj_base() + nd2(); }
fn w_tmix_k_base() -> u32 { return w_x_proj_base() + nd2(); }
fn w_tmix_v_base() -> u32 { return w_tmix_k_base() + shape.d_model; }
fn w_tmix_r_base() -> u32 { return w_tmix_v_base() + shape.d_model; }
fn w_tmix_a_base() -> u32 { return w_tmix_r_base() + shape.d_model; }
fn w_key_base() -> u32 { return w_tmix_a_base() + shape.d_model; }
fn w_value_base() -> u32 { return w_key_base() + nd2(); }
fn w_receptance_base() -> u32 { return w_value_base() + nd2(); }
fn w_decay_base() -> u32 { return w_receptance_base() + nd2(); }
fn b_decay_base() -> u32 { return w_decay_base() + nd2(); }
fn w_out_base() -> u32 { return b_decay_base() + shape.d_model; }
fn scale_logit_base() -> u32 { return w_out_base() + nd2(); }

fn s_px_base() -> u32 { return 0u; }
fn s_key_base() -> u32 { return s_px_base() + n3(); }
fn s_value_base() -> u32 { return s_key_base() + n3(); }
fn s_receptance_base() -> u32 { return s_value_base() + n3(); }
fn s_decay_base() -> u32 { return s_receptance_base() + n3(); }
fn s_state_base() -> u32 { return s_decay_base() + n3(); }
fn s_mass_base() -> u32 { return s_state_base() + n3(); }

fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }
fn idx2(row: u32, col: u32) -> u32 { return row * shape.d_model + col; }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn softplus(x: f32) -> f32 { return log(1.0 + exp(-abs(x))) + max(x, 0.0); }

@compute @workgroup_size(8, 8, 1)
fn context_base_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var p_sum = 0.0;
    var x_sum = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let off = idx3(b, t, col);
        let p = inputs[input_proposal_base() + off];
        let x = inputs[input_x_base() + off];
        p_sum = p_sum + p * p;
        x_sum = x_sum + x * x;
    }
    let p_rms = sqrt(p_sum / f32(shape.d_model) + 1.0e-6);
    let x_rms = sqrt(x_sum / f32(shape.d_model) + 1.0e-6);
    var p_acc = 0.0;
    var x_acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let off = idx3(b, t, col);
        let pn = inputs[input_proposal_base() + off] / p_rms * weights[w_norm_p_base() + col];
        let xn = inputs[input_x_base() + off] / x_rms * weights[w_norm_x_base() + col];
        p_acc = p_acc + weights[w_p_proj_base() + idx2(row, col)] * pn;
        x_acc = x_acc + weights[w_x_proj_base() + idx2(row, col)] * xn;
    }
    scratch[s_px_base() + idx3(b, t, row)] = p_acc + x_acc;
}

@compute @workgroup_size(8, 8, 1)
fn context_project_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var k_acc = 0.0;
    var v_acc = 0.0;
    var r_acc = 0.0;
    var a_acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let cur = scratch[s_px_base() + idx3(b, t, col)];
        var prev = 0.0;
        if (t > 0u) { prev = scratch[s_px_base() + idx3(b, t - 1u, col)]; }
        let xk = cur * weights[w_tmix_k_base() + col] + prev * (1.0 - weights[w_tmix_k_base() + col]);
        let xv = cur * weights[w_tmix_v_base() + col] + prev * (1.0 - weights[w_tmix_v_base() + col]);
        let xr = cur * weights[w_tmix_r_base() + col] + prev * (1.0 - weights[w_tmix_r_base() + col]);
        let xa = cur * weights[w_tmix_a_base() + col] + prev * (1.0 - weights[w_tmix_a_base() + col]);
        k_acc = k_acc + weights[w_key_base() + idx2(row, col)] * xk;
        v_acc = v_acc + weights[w_value_base() + idx2(row, col)] * xv;
        r_acc = r_acc + weights[w_receptance_base() + idx2(row, col)] * xr;
        a_acc = a_acc + weights[w_decay_base() + idx2(row, col)] * xa;
    }
    let off = idx3(b, t, row);
    scratch[s_key_base() + off] = softplus(k_acc);
    scratch[s_value_base() + off] = v_acc;
    scratch[s_receptance_base() + off] = sigmoid(r_acc);
    scratch[s_decay_base() + off] = 0.10 + 0.85 * sigmoid(weights[b_decay_base() + row] + a_acc);
}

@compute @workgroup_size(1, 64, 1)
fn context_scan_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let d = gid.y;
    if (b >= shape.batch_size || d >= shape.d_model) { return; }
    var state = 0.0;
    var mass = 0.0;
    for (var t = 0u; t < shape.seq_len; t = t + 1u) {
        let off = idx3(b, t, d);
        let decay = scratch[s_decay_base() + off];
        let key = scratch[s_key_base() + off];
        state = decay * state + key * scratch[s_value_base() + off];
        mass = decay * mass + key;
        scratch[s_state_base() + off] = state;
        scratch[s_mass_base() + off] = mass;
    }
}

@compute @workgroup_size(8, 8, 1)
fn context_read_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let off = idx3(b, t, col);
        let read = scratch[s_receptance_base() + off] * scratch[s_state_base() + off] / max(abs(scratch[s_mass_base() + off]), 1.0e-6);
        acc = acc + weights[w_out_base() + idx2(row, col)] * read;
    }
    outputs[idx3(b, t, row)] = sigmoid(weights[scale_logit_base()]) * acc;
}
