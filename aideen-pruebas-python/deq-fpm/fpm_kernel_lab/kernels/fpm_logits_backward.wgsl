struct Shape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    vocab_size: u32,
};
@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;

fn n2() -> u32 { return shape.batch_size * shape.seq_len; }
fn n3() -> u32 { return shape.batch_size * shape.seq_len * shape.d_model; }
fn proposal_base() -> u32 { return 0u; }
fn u_star_base() -> u32 { return n3(); }
fn grad_logits_base() -> u32 { return 2u * n3(); }
fn w_norm_base() -> u32 { return 0u; }
fn w_embedding_base() -> u32 { return shape.d_model; }
fn scratch_z_base() -> u32 { return 0u; }
fn scratch_normed_base() -> u32 { return n3(); }
fn scratch_grad_normed_base() -> u32 { return 2u * n3(); }
fn out_grad_z_base() -> u32 { return 0u; }
fn out_grad_norm_base() -> u32 { return n3(); }
fn out_grad_embedding_base() -> u32 { return n3() + shape.d_model; }
fn idx3(flat_bt: u32, d: u32) -> u32 { return flat_bt * shape.d_model + d; }
fn idx_logits(flat_bt: u32, v: u32) -> u32 { return flat_bt * shape.vocab_size + v; }

@compute @workgroup_size(8, 8, 1)
fn logits_bwd_prepare_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    var sumsq = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let off = idx3(flat_bt, col);
        let z = inputs[proposal_base() + off] + inputs[u_star_base() + off];
        sumsq = sumsq + z * z;
    }
    let rms = sqrt(sumsq / f32(shape.d_model) + 1.0e-6);
    let off = idx3(flat_bt, row);
    let z_row = inputs[proposal_base() + off] + inputs[u_star_base() + off];
    scratch[scratch_z_base() + off] = z_row;
    scratch[scratch_normed_base() + off] = z_row / rms * weights[w_norm_base() + row];
}

@compute @workgroup_size(8, 8, 1)
fn logits_bwd_grad_normed_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    var acc = 0.0;
    for (var v = 0u; v < shape.vocab_size; v = v + 1u) {
        acc = acc + inputs[grad_logits_base() + idx_logits(flat_bt, v)] * weights[w_embedding_base() + v * shape.d_model + row];
    }
    scratch[scratch_grad_normed_base() + idx3(flat_bt, row)] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn logits_bwd_grad_z_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    var sumsq = 0.0;
    var dot_qz = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let off = idx3(flat_bt, col);
        let z = scratch[scratch_z_base() + off];
        let q = scratch[scratch_grad_normed_base() + off] * weights[w_norm_base() + col];
        sumsq = sumsq + z * z;
        dot_qz = dot_qz + q * z;
    }
    let rms = sqrt(sumsq / f32(shape.d_model) + 1.0e-6);
    let off = idx3(flat_bt, row);
    let z_row = scratch[scratch_z_base() + off];
    let q_row = scratch[scratch_grad_normed_base() + off] * weights[w_norm_base() + row];
    let inv_rms = 1.0 / rms;
    let corr = dot_qz / (f32(shape.d_model) * rms * rms * rms);
    outputs[out_grad_z_base() + off] = q_row * inv_rms - z_row * corr;
}

@compute @workgroup_size(256, 1, 1)
fn logits_bwd_grad_norm_weight_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= shape.d_model) { return; }
    var acc = 0.0;
    for (var flat_bt = 0u; flat_bt < n2(); flat_bt = flat_bt + 1u) {
        var sumsq = 0.0;
        for (var col = 0u; col < shape.d_model; col = col + 1u) {
            let z = scratch[scratch_z_base() + idx3(flat_bt, col)];
            sumsq = sumsq + z * z;
        }
        let rms = sqrt(sumsq / f32(shape.d_model) + 1.0e-6);
        let z_row = scratch[scratch_z_base() + idx3(flat_bt, row)];
        acc = acc + scratch[scratch_grad_normed_base() + idx3(flat_bt, row)] * (z_row / rms);
    }
    outputs[out_grad_norm_base() + row] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn logits_bwd_grad_embedding_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vocab = gid.x;
    let row = gid.y;
    if (vocab >= shape.vocab_size || row >= shape.d_model) { return; }
    var acc = 0.0;
    for (var flat_bt = 0u; flat_bt < n2(); flat_bt = flat_bt + 1u) {
        acc = acc + inputs[grad_logits_base() + idx_logits(flat_bt, vocab)] * scratch[scratch_normed_base() + idx3(flat_bt, row)];
    }
    outputs[out_grad_embedding_base() + vocab * shape.d_model + row] = acc;
}
