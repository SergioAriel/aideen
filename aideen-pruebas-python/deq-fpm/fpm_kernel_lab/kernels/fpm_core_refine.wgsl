struct Shape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    hidden_dim: u32,
    kernel_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    deq_beta: f32,
    refine_scale_range: f32,
    _pad3: f32,
    _pad4: f32,
};

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;

fn n3() -> u32 { return shape.batch_size * shape.seq_len * shape.d_model; }
fn nbd() -> u32 { return shape.batch_size * shape.d_model; }
fn nh3() -> u32 { return shape.batch_size * shape.seq_len * shape.hidden_dim; }
fn nd2() -> u32 { return shape.d_model * shape.d_model; }

fn input_u_base() -> u32 { return 0u; }
fn input_proposal_base() -> u32 { return input_u_base() + n3(); }
fn input_x_base() -> u32 { return input_proposal_base() + n3(); }
fn input_context_base() -> u32 { return input_x_base() + n3(); }
fn input_memory_read_base() -> u32 { return input_context_base() + n3(); }

fn w_norm_u_base() -> u32 { return 0u; }
fn w_norm_p_base() -> u32 { return w_norm_u_base() + shape.d_model; }
fn w_norm_x_base() -> u32 { return w_norm_p_base() + shape.d_model; }
fn w_u_conv_base() -> u32 { return w_norm_x_base() + shape.d_model; }
fn w_u_proj_base() -> u32 { return w_u_conv_base() + shape.d_model * shape.kernel_size; }
fn w_p_proj_base() -> u32 { return w_u_proj_base() + nd2(); }
fn w_x_proj_base() -> u32 { return w_p_proj_base() + nd2(); }
fn w_mlp0_base() -> u32 { return w_x_proj_base() + nd2(); }
fn b_mlp0_base() -> u32 { return w_mlp0_base() + shape.hidden_dim * shape.d_model; }
fn w_mlp2_base() -> u32 { return b_mlp0_base() + shape.hidden_dim; }
fn b_mlp2_base() -> u32 { return w_mlp2_base() + shape.d_model * shape.hidden_dim; }
fn lambda_logit_base() -> u32 { return b_mlp2_base() + shape.d_model; }
fn scale_logit_base() -> u32 { return lambda_logit_base() + 1u; }
fn w_dyn_base() -> u32 { return scale_logit_base() + 1u; }
fn b_dyn_base() -> u32 { return w_dyn_base() + nd2(); }

fn s_norm_u_base() -> u32 { return 0u; }
fn s_norm_p_base() -> u32 { return s_norm_u_base() + n3(); }
fn s_norm_x_base() -> u32 { return s_norm_p_base() + n3(); }
fn s_u_local_base() -> u32 { return s_norm_x_base() + n3(); }
fn s_u_branch_base() -> u32 { return s_u_local_base() + n3(); }
fn s_p_branch_base() -> u32 { return s_u_branch_base() + n3(); }
fn s_x_branch_base() -> u32 { return s_p_branch_base() + n3(); }
fn s_h_base() -> u32 { return s_x_branch_base() + n3(); }
fn s_h_mean_base() -> u32 { return s_h_base() + n3(); }
fn s_mlp0_base() -> u32 { return s_h_mean_base() + nbd(); }
fn s_raw_base() -> u32 { return s_mlp0_base() + nh3(); }

fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }
fn idxh(b: u32, t: u32, h: u32) -> u32 { return (b * shape.seq_len + t) * shape.hidden_dim + h; }
fn idx2(row: u32, col: u32, cols: u32) -> u32 { return row * cols + col; }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

fn erff_precise(a: f32) -> f32 {
    let t = abs(a);
    let s = a * a;
    if (t > 1.0) {
        var r = 2.58907676e-5;
        r = r * t + -5.64874616e-4;
        var u = 5.66795561e-3;
        u = u * t + -3.51759829e-2;
        r = r * s + u;
        r = r * t + 1.54329389e-1;
        r = r * t + 9.15674746e-1;
        r = r * t + 6.28459513e-1;
        r = r * t + t;
        let tail = 1.0 - exp2(-r);
        return select(tail, -tail, a < 0.0);
    }
    var r = -5.58853149e-4;
    r = r * s + 4.90735564e-3;
    r = r * s + -2.67030653e-2;
    r = r * s + 1.12799220e-1;
    r = r * s + -3.76123011e-1;
    r = r * s + 1.28379121e-1;
    return r * a + a;
}
fn gelu_exact_like(x: f32) -> f32 { return 0.5 * x * (1.0 + erff_precise(x * 0.70710678118654752440)); }

fn rms_from_input(base: u32, b: u32, t: u32) -> f32 {
    var sum = 0.0;
    for (var k = 0u; k < shape.d_model; k = k + 1u) {
        let v = inputs[base + idx3(b, t, k)];
        sum = sum + v * v;
    }
    return sqrt(sum / f32(shape.d_model) + 1.0e-6);
}
fn rms_from_scratch(base: u32, b: u32, t: u32) -> f32 {
    var sum = 0.0;
    for (var k = 0u; k < shape.d_model; k = k + 1u) {
        let v = scratch[base + idx3(b, t, k)];
        sum = sum + v * v;
    }
    return sqrt(sum / f32(shape.d_model) + 1.0e-6);
}

@compute @workgroup_size(8, 8, 1)
fn core_norm_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    let off = idx3(b, t, d);
    scratch[s_norm_u_base() + off] = inputs[input_u_base() + off] / rms_from_input(input_u_base(), b, t) * weights[w_norm_u_base() + d];
    scratch[s_norm_p_base() + off] = inputs[input_proposal_base() + off] / rms_from_input(input_proposal_base(), b, t) * weights[w_norm_p_base() + d];
    scratch[s_norm_x_base() + off] = inputs[input_x_base() + off] / rms_from_input(input_x_base(), b, t) * weights[w_norm_x_base() + d];
}

@compute @workgroup_size(8, 8, 1)
fn core_u_local_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var acc = 0.0;
    for (var k = 0u; k < shape.kernel_size; k = k + 1u) {
        let back = shape.kernel_size - 1u - k;
        if (t >= back) {
            acc = acc + scratch[s_norm_u_base() + idx3(b, t - back, d)] * weights[w_u_conv_base() + d * shape.kernel_size + k];
        }
    }
    scratch[s_u_local_base() + idx3(b, t, d)] = acc;
}

fn dot_d(input_base: u32, weight_base: u32, b: u32, t: u32, row: u32) -> f32 {
    var acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        acc = acc + weights[weight_base + idx2(row, col, shape.d_model)] * scratch[input_base + idx3(b, t, col)];
    }
    return acc;
}

@compute @workgroup_size(8, 8, 1)
fn core_branch_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var u_acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let u_in = scratch[s_norm_u_base() + idx3(b, t, col)] + scratch[s_u_local_base() + idx3(b, t, col)];
        u_acc = u_acc + weights[w_u_proj_base() + idx2(row, col, shape.d_model)] * u_in;
    }
    let off = idx3(b, t, row);
    scratch[s_u_branch_base() + off] = u_acc;
    scratch[s_p_branch_base() + off] = dot_d(s_norm_p_base(), w_p_proj_base(), b, t, row);
    scratch[s_x_branch_base() + off] = dot_d(s_norm_x_base(), w_x_proj_base(), b, t, row);
}

@compute @workgroup_size(8, 8, 1)
fn core_h_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    let off = idx3(b, t, d);
    let ru = rms_from_scratch(s_u_branch_base(), b, t);
    let rp = rms_from_scratch(s_p_branch_base(), b, t);
    let rx = rms_from_scratch(s_x_branch_base(), b, t);
    let rc = rms_from_input(input_context_base(), b, t);
    scratch[s_h_base() + off] = scratch[s_u_branch_base() + off] / ru
        + scratch[s_p_branch_base() + off] / rp
        + scratch[s_x_branch_base() + off] / rx
        + inputs[input_context_base() + off] / rc;
}

@compute @workgroup_size(8, 8, 1)
fn core_h_mean_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let d = gid.y;
    if (b >= shape.batch_size || d >= shape.d_model) { return; }
    var acc = 0.0;
    for (var t = 0u; t < shape.seq_len; t = t + 1u) {
        acc = acc + scratch[s_h_base() + idx3(b, t, d)];
    }
    scratch[s_h_mean_base() + b * shape.d_model + d] = acc / f32(shape.seq_len);
}

@compute @workgroup_size(8, 8, 1)
fn core_mlp0_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || row >= shape.hidden_dim) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var acc = weights[b_mlp0_base() + row];
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        acc = acc + weights[w_mlp0_base() + idx2(row, col, shape.d_model)] * scratch[s_h_base() + idx3(b, t, col)];
    }
    scratch[s_mlp0_base() + idxh(b, t, row)] = gelu_exact_like(acc);
}

@compute @workgroup_size(8, 8, 1)
fn core_raw_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var acc = weights[b_mlp2_base() + row];
    for (var col = 0u; col < shape.hidden_dim; col = col + 1u) {
        acc = acc + weights[w_mlp2_base() + idx2(row, col, shape.hidden_dim)] * scratch[s_mlp0_base() + idxh(b, t, col)];
    }
    scratch[s_raw_base() + idx3(b, t, row)] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn core_u_next_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var raw_sum = 0.0;
    for (var k = 0u; k < shape.d_model; k = k + 1u) {
        let rv = scratch[s_raw_base() + idx3(b, t, k)];
        raw_sum = raw_sum + rv * rv;
    }
    let raw_rms = max(sqrt(raw_sum / f32(shape.d_model)), 1.0e-6);
    var channel_logit = weights[b_dyn_base() + d];
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        channel_logit = channel_logit + weights[w_dyn_base() + idx2(d, col, shape.d_model)] * scratch[s_h_mean_base() + b * shape.d_model + col];
    }
    let scale_factor = (1.0 - shape.refine_scale_range) + (2.0 * shape.refine_scale_range * sigmoid(channel_logit));
    let lam = sigmoid(weights[lambda_logit_base()]);
    let base_scale = sigmoid(weights[scale_logit_base()]);
    let off = idx3(b, t, d);
    let candidate = lam * inputs[input_u_base() + off]
        + (base_scale * scale_factor) * (scratch[s_raw_base() + off] / raw_rms)
        + inputs[input_memory_read_base() + off];
    outputs[off] = (1.0 - shape.deq_beta) * inputs[input_u_base() + off] + shape.deq_beta * candidate;
}
