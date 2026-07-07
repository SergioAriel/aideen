struct Shape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    _pad0: u32,
    deq_beta: f32,
    refine_scale_range: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;

fn n3() -> u32 { return shape.batch_size * shape.seq_len * shape.d_model; }
fn nbd() -> u32 { return shape.batch_size * shape.d_model; }
fn nd2() -> u32 { return shape.d_model * shape.d_model; }

fn input_u_base() -> u32 { return 0u; }
fn input_raw_base() -> u32 { return input_u_base() + n3(); }
fn input_h_mean_base() -> u32 { return input_raw_base() + n3(); }
fn input_memory_read_base() -> u32 { return input_h_mean_base() + nbd(); }
fn input_grad_u_next_base() -> u32 { return input_memory_read_base() + n3(); }

fn w_lambda_logit_base() -> u32 { return 0u; }
fn w_scale_logit_base() -> u32 { return w_lambda_logit_base() + 1u; }
fn w_dyn_base() -> u32 { return w_scale_logit_base() + 1u; }
fn b_dyn_base() -> u32 { return w_dyn_base() + nd2(); }

fn s_channel_grad_base() -> u32 { return 0u; }

fn out_u_next_base() -> u32 { return 0u; }
fn out_grad_u_base() -> u32 { return out_u_next_base() + n3(); }
fn out_grad_raw_base() -> u32 { return out_grad_u_base() + n3(); }
fn out_grad_h_mean_base() -> u32 { return out_grad_raw_base() + n3(); }
fn out_grad_memory_read_base() -> u32 { return out_grad_h_mean_base() + nbd(); }
fn out_grad_lambda_logit_base() -> u32 { return out_grad_memory_read_base() + n3(); }
fn out_grad_scale_logit_base() -> u32 { return out_grad_lambda_logit_base() + 1u; }
fn out_grad_dyn_weight_base() -> u32 { return out_grad_scale_logit_base() + 1u; }
fn out_grad_dyn_bias_base() -> u32 { return out_grad_dyn_weight_base() + nd2(); }

fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }
fn idx2(row: u32, col: u32, cols: u32) -> u32 { return row * cols + col; }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

fn raw_rms(b: u32, t: u32) -> f32 {
    var sum = 0.0;
    for (var k = 0u; k < shape.d_model; k = k + 1u) {
        let v = inputs[input_raw_base() + idx3(b, t, k)];
        sum = sum + v * v;
    }
    return max(sqrt(sum / f32(shape.d_model)), 1.0e-6);
}

fn channel_logit(b: u32, d: u32) -> f32 {
    var acc = weights[b_dyn_base() + d];
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        acc = acc + weights[w_dyn_base() + idx2(d, col, shape.d_model)] * inputs[input_h_mean_base() + b * shape.d_model + col];
    }
    return acc;
}

fn scale_factor_from_logit(logit: f32) -> f32 {
    return (1.0 - shape.refine_scale_range) + (2.0 * shape.refine_scale_range * sigmoid(logit));
}

@compute @workgroup_size(8, 8, 1)
fn unext_bwd_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    let off = idx3(b, t, d);
    let beta = shape.deq_beta;
    let lam = sigmoid(weights[w_lambda_logit_base()]);
    let base_scale = sigmoid(weights[w_scale_logit_base()]);
    let ch = channel_logit(b, d);
    let scale_factor = scale_factor_from_logit(ch);
    let rms = raw_rms(b, t);
    let raw_d = inputs[input_raw_base() + off];
    let u = inputs[input_u_base() + off];
    let mem = inputs[input_memory_read_base() + off];
    let grad_out = inputs[input_grad_u_next_base() + off];

    let candidate = lam * u + (base_scale * scale_factor) * (raw_d / rms) + mem;
    outputs[out_u_next_base() + off] = (1.0 - beta) * u + beta * candidate;
    outputs[out_grad_u_base() + off] = grad_out * ((1.0 - beta) + beta * lam);
    outputs[out_grad_memory_read_base() + off] = grad_out * beta;

    var dot = 0.0;
    for (var k = 0u; k < shape.d_model; k = k + 1u) {
        let ch_k = channel_logit(b, k);
        let sf_k = scale_factor_from_logit(ch_k);
        let gy_k = inputs[input_grad_u_next_base() + idx3(b, t, k)] * beta * base_scale * sf_k;
        let raw_k = inputs[input_raw_base() + idx3(b, t, k)];
        dot = dot + gy_k * raw_k;
    }
    let gy = grad_out * beta * base_scale * scale_factor;
    outputs[out_grad_raw_base() + off] = gy / rms - raw_d * dot / (f32(shape.d_model) * rms * rms * rms);
}

@compute @workgroup_size(8, 8, 1)
fn unext_bwd_channel_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let d = gid.y;
    if (b >= shape.batch_size || d >= shape.d_model) { return; }
    let beta = shape.deq_beta;
    let base_scale = sigmoid(weights[w_scale_logit_base()]);
    let ch = channel_logit(b, d);
    let sig = sigmoid(ch);
    let dsf = 2.0 * shape.refine_scale_range * sig * (1.0 - sig);
    var acc = 0.0;
    for (var t = 0u; t < shape.seq_len; t = t + 1u) {
        let rms = raw_rms(b, t);
        let off = idx3(b, t, d);
        let y = inputs[input_raw_base() + off] / rms;
        let grad_out = inputs[input_grad_u_next_base() + off];
        acc = acc + grad_out * beta * base_scale * y * dsf;
    }
    scratch[s_channel_grad_base() + b * shape.d_model + d] = acc;
}

@compute @workgroup_size(1, 1, 1)
fn unext_bwd_scalars_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > 0u) { return; }
    let beta = shape.deq_beta;
    let lam = sigmoid(weights[w_lambda_logit_base()]);
    let base_scale = sigmoid(weights[w_scale_logit_base()]);
    var grad_lam = 0.0;
    var grad_base = 0.0;
    for (var b = 0u; b < shape.batch_size; b = b + 1u) {
        for (var t = 0u; t < shape.seq_len; t = t + 1u) {
            let rms = raw_rms(b, t);
            for (var d = 0u; d < shape.d_model; d = d + 1u) {
                let off = idx3(b, t, d);
                let grad_out = inputs[input_grad_u_next_base() + off];
                let ch = channel_logit(b, d);
                let sf = scale_factor_from_logit(ch);
                grad_lam = grad_lam + grad_out * beta * inputs[input_u_base() + off];
                grad_base = grad_base + grad_out * beta * sf * (inputs[input_raw_base() + off] / rms);
            }
        }
    }
    outputs[out_grad_lambda_logit_base()] = grad_lam * lam * (1.0 - lam);
    outputs[out_grad_scale_logit_base()] = grad_base * base_scale * (1.0 - base_scale);
}

@compute @workgroup_size(8, 8, 1)
fn unext_bwd_h_mean_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let col = gid.y;
    if (b >= shape.batch_size || col >= shape.d_model) { return; }
    var acc = 0.0;
    for (var row = 0u; row < shape.d_model; row = row + 1u) {
        acc = acc + scratch[s_channel_grad_base() + b * shape.d_model + row] * weights[w_dyn_base() + idx2(row, col, shape.d_model)];
    }
    outputs[out_grad_h_mean_base() + b * shape.d_model + col] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn unext_bwd_dyn_weight_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let col = gid.y;
    if (row >= shape.d_model || col >= shape.d_model) { return; }
    var acc = 0.0;
    for (var b = 0u; b < shape.batch_size; b = b + 1u) {
        acc = acc + scratch[s_channel_grad_base() + b * shape.d_model + row] * inputs[input_h_mean_base() + b * shape.d_model + col];
    }
    outputs[out_grad_dyn_weight_base() + idx2(row, col, shape.d_model)] = acc;
}

@compute @workgroup_size(256, 1, 1)
fn unext_bwd_dyn_bias_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= shape.d_model) { return; }
    var acc = 0.0;
    for (var b = 0u; b < shape.batch_size; b = b + 1u) {
        acc = acc + scratch[s_channel_grad_base() + b * shape.d_model + d];
    }
    outputs[out_grad_dyn_bias_base() + d] = acc;
}
