struct Shape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    hidden_dim: u32,
    kernel_size: u32,
    vocab_size: u32,
    _pad0: u32,
    _pad1: u32,
};
@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;

fn n2() -> u32 { return shape.batch_size * shape.seq_len; }
fn n3() -> u32 { return shape.batch_size * shape.seq_len * shape.d_model; }
fn nd2() -> u32 { return shape.d_model * shape.d_model; }
fn hd() -> u32 { return shape.hidden_dim * shape.d_model; }
fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }
fn idx2(row: u32, col: u32) -> u32 { return row * shape.d_model + col; }
fn idx2h(row: u32, col: u32) -> u32 { return row * shape.d_model + col; }
fn idx_dh(row: u32, col: u32) -> u32 { return row * shape.hidden_dim + col; }

fn w_embedding_base() -> u32 { return 0u; }
fn w_norm_base() -> u32 { return w_embedding_base() + shape.vocab_size * shape.d_model; }
fn w_conv_base() -> u32 { return w_norm_base() + shape.d_model; }
fn w_point_base() -> u32 { return w_conv_base() + shape.d_model * shape.kernel_size; }
fn w_mlp0_base() -> u32 { return w_point_base() + nd2(); }
fn b_mlp0_base() -> u32 { return w_mlp0_base() + hd(); }
fn w_mlp2_base() -> u32 { return b_mlp0_base() + shape.hidden_dim; }
fn b_mlp2_base() -> u32 { return w_mlp2_base() + shape.d_model * shape.hidden_dim; }
fn w_out_norm_base() -> u32 { return b_mlp2_base() + shape.d_model; }

fn s_xn_base() -> u32 { return 0u; }
fn s_local_base() -> u32 { return s_xn_base() + n3(); }
fn s_h_base() -> u32 { return s_local_base() + n3(); }
fn s_hidden_base() -> u32 { return s_h_base() + n3(); }
fn s_raw_base() -> u32 { return s_hidden_base() + shape.batch_size * shape.seq_len * shape.hidden_dim; }

fn out_x_base() -> u32 { return 0u; }
fn out_proposal_base() -> u32 { return n3(); }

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
fn gelu_exact_like(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erff_precise(x * 0.70710678118654752440));
}

@compute @workgroup_size(8, 8, 1)
fn proposal_embed_norm_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    let token = u32(inputs[flat_bt]);
    var sum = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let x = weights[w_embedding_base() + token * shape.d_model + col];
        sum = sum + x * x;
    }
    let rms = sqrt(sum / f32(shape.d_model) + 1.0e-6);
    let x_row = weights[w_embedding_base() + token * shape.d_model + row];
    let off = idx3(b, t, row);
    outputs[out_x_base() + off] = x_row;
    scratch[s_xn_base() + off] = x_row / rms * weights[w_norm_base() + row];
}

@compute @workgroup_size(8, 8, 1)
fn proposal_local_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var acc = 0.0;
    for (var kk = 0u; kk < shape.kernel_size; kk = kk + 1u) {
        let src_t_signed = i32(t) + i32(kk) - i32(shape.kernel_size - 1u);
        if (src_t_signed >= 0) {
            let src_t = u32(src_t_signed);
            acc = acc + weights[w_conv_base() + row * shape.kernel_size + kk] * scratch[s_xn_base() + idx3(b, src_t, row)];
        }
    }
    scratch[s_local_base() + idx3(b, t, row)] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn proposal_point_h_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var point = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        point = point + weights[w_point_base() + idx2(row, col)] * gelu_exact_like(scratch[s_local_base() + idx3(b, t, col)]);
    }
    let off = idx3(b, t, row);
    scratch[s_h_base() + off] = scratch[s_xn_base() + off] + scratch[s_local_base() + off] + point;
}

@compute @workgroup_size(8, 8, 1)
fn proposal_mlp0_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.hidden_dim) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var acc = weights[b_mlp0_base() + row];
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        acc = acc + weights[w_mlp0_base() + idx2h(row, col)] * scratch[s_h_base() + idx3(b, t, col)];
    }
    scratch[s_hidden_base() + flat_bt * shape.hidden_dim + row] = gelu_exact_like(acc);
}

@compute @workgroup_size(8, 8, 1)
fn proposal_raw_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    var acc = weights[b_mlp2_base() + row];
    for (var col = 0u; col < shape.hidden_dim; col = col + 1u) {
        acc = acc + weights[w_mlp2_base() + idx_dh(row, col)] * scratch[s_hidden_base() + flat_bt * shape.hidden_dim + col];
    }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    scratch[s_raw_base() + idx3(b, t, row)] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn proposal_out_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var sum = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let y = scratch[s_h_base() + idx3(b, t, col)] + scratch[s_raw_base() + idx3(b, t, col)];
        sum = sum + y * y;
    }
    let rms = sqrt(sum / f32(shape.d_model) + 1.0e-6);
    let off = idx3(b, t, row);
    let y_row = scratch[s_h_base() + off] + scratch[s_raw_base() + off];
    outputs[out_proposal_base() + off] = y_row / rms * weights[w_out_norm_base() + row];
}
