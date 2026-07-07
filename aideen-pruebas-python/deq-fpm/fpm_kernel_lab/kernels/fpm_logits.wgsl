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
fn w_norm_base() -> u32 { return 0u; }
fn w_embedding_base() -> u32 { return shape.d_model; }
fn z_base() -> u32 { return 0u; }
fn zn_base() -> u32 { return n3(); }
fn logits_base() -> u32 { return 0u; }
fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }
fn idx_logits(flat_bt: u32, v: u32) -> u32 { return flat_bt * shape.vocab_size + v; }

@compute @workgroup_size(8, 8, 1)
fn logits_norm_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let row = gid.y;
    if (flat_bt >= n2() || row >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var sum = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        let off = idx3(b, t, col);
        let z = inputs[proposal_base() + off] + inputs[u_star_base() + off];
        sum = sum + z * z;
    }
    let rms = sqrt(sum / f32(shape.d_model) + 1.0e-6);
    let off = idx3(b, t, row);
    let z_row = inputs[proposal_base() + off] + inputs[u_star_base() + off];
    scratch[z_base() + off] = z_row;
    scratch[zn_base() + off] = z_row / rms * weights[w_norm_base() + row];
}

@compute @workgroup_size(8, 8, 1)
fn logits_head_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let vocab = gid.y;
    if (flat_bt >= n2() || vocab >= shape.vocab_size) { return; }
    let b = flat_bt / shape.seq_len;
    let t = flat_bt % shape.seq_len;
    var acc = 0.0;
    for (var col = 0u; col < shape.d_model; col = col + 1u) {
        acc = acc + weights[w_embedding_base() + vocab * shape.d_model + col] * scratch[zn_base() + idx3(b, t, col)];
    }
    outputs[logits_base() + idx_logits(flat_bt, vocab)] = acc;
}
