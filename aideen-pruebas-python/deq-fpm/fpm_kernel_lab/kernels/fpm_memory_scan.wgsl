struct Shape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    _pad0: u32,
    memory_scale: f32,
    decay_min: f32,
    decay_max: f32,
    write_scale: f32,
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
fn input_proposal_base() -> u32 { return input_u_base() + n3(); }
fn input_context_base() -> u32 { return input_proposal_base() + n3(); }
fn input_boundary_base() -> u32 { return input_context_base() + n3(); }

fn w_key_base() -> u32 { return 0u; }
fn w_value_base() -> u32 { return w_key_base() + nd2(); }
fn w_decay_base() -> u32 { return w_value_base() + nd2(); }
fn w_gate_base() -> u32 { return w_decay_base() + nd2(); }
fn b_gate_base() -> u32 { return w_gate_base() + nd2(); }
fn w_out_base() -> u32 { return b_gate_base() + shape.d_model; }
fn norm_mem_weight_base() -> u32 { return w_out_base() + nd2(); }

fn scratch_source_base() -> u32 { return 0u; }
fn scratch_key_base() -> u32 { return scratch_source_base() + n3(); }
fn scratch_value_base() -> u32 { return scratch_key_base() + n3(); }
fn scratch_decay_base() -> u32 { return scratch_value_base() + n3(); }
fn scratch_gate_base() -> u32 { return scratch_decay_base() + n3(); }

fn out_memory_base() -> u32 { return 0u; }
fn out_read_base() -> u32 { return out_memory_base() + n3(); }

fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }
fn idx2(row: u32, col: u32) -> u32 { return row * shape.d_model + col; }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn softplus(x: f32) -> f32 { return log(1.0 + exp(-abs(x))) + max(x, 0.0); }

@compute @workgroup_size(8, 8, 1)
fn fpm_source_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var pu_sum = 0.0;
    var ctx_sum = 0.0;
    for (var k = 0u; k < shape.d_model; k = k + 1u) {
        let off = idx3(b, t, k);
        let pu = inputs[input_proposal_base() + off] + inputs[input_u_base() + off];
        let cx = inputs[input_context_base() + off];
        pu_sum = pu_sum + pu * pu;
        ctx_sum = ctx_sum + cx * cx;
    }
    let pu_rms = sqrt(pu_sum / f32(shape.d_model) + 1.0e-6);
    let ctx_rms = sqrt(ctx_sum / f32(shape.d_model) + 1.0e-6);
    let off = idx3(b, t, d);
    scratch[scratch_source_base() + off] =
        (inputs[input_proposal_base() + off] + inputs[input_u_base() + off]) / pu_rms
        + inputs[input_context_base() + off] / ctx_rms;
}

fn weight_base(kind: u32) -> u32 {
    if (kind == 0u) { return w_key_base(); }
    if (kind == 1u) { return w_value_base(); }
    if (kind == 2u) { return w_decay_base(); }
    return w_gate_base();
}

fn dot_source_weight(b: u32, t: u32, row: u32, kind: u32) -> f32 {
    let base = weight_base(kind);
    var acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        acc = acc + weights[base + idx2(row, col)] * scratch[scratch_source_base() + idx3(b, t, col)];
    }
    return acc;
}

@compute @workgroup_size(8, 8, 1)
fn fpm_project_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    let off = idx3(b, t, d);
    scratch[scratch_key_base() + off] = softplus(dot_source_weight(b, t, d, 0u));
    scratch[scratch_value_base() + off] = tanh(dot_source_weight(b, t, d, 1u));
    let decay_raw = sigmoid(dot_source_weight(b, t, d, 2u));
    scratch[scratch_decay_base() + off] = shape.decay_min + (shape.decay_max - shape.decay_min) * decay_raw;
    scratch[scratch_gate_base() + off] = sigmoid(dot_source_weight(b, t, d, 3u) + weights[b_gate_base() + d]);
}

@compute @workgroup_size(1, 64, 1)
fn fpm_scan_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let d = gid.y;
    if (b >= shape.batch_size || d >= shape.d_model) { return; }
    var state = inputs[input_boundary_base() + b * shape.d_model + d];
    for (var t = 0u; t < shape.seq_len; t = t + 1u) {
        let off = idx3(b, t, d);
        state = scratch[scratch_decay_base() + off] * state
              + shape.write_scale * scratch[scratch_key_base() + off] * scratch[scratch_value_base() + off];
        outputs[out_memory_base() + off] = state;
    }
}

@compute @workgroup_size(8, 8, 1)
fn fpm_read_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var sum_sq = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let st = outputs[out_memory_base() + idx3(b, t, col)];
        sum_sq = sum_sq + st * st;
    }
    let rms = sqrt(sum_sq / f32(shape.d_model) + 1.0e-6);
    var acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let normed = (outputs[out_memory_base() + idx3(b, t, col)] / rms) * weights[norm_mem_weight_base() + col];
        acc = acc + weights[w_out_base() + idx2(row, col)] * normed;
    }
    let off = idx3(b, t, row);
    outputs[out_read_base() + off] = shape.memory_scale * scratch[scratch_gate_base() + off] * acc;
}
