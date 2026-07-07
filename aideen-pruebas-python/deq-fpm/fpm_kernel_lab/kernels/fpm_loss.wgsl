struct Shape {
    batch_size: u32,
    seq_len: u32,
    vocab_size: u32,
    token_count: u32,
};
@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputs: array<f32>;

fn logits_base() -> u32 { return 0u; }
fn targets_base() -> u32 { return shape.token_count * shape.vocab_size; }
fn partial_base() -> u32 { return shape.token_count; }
fn grad_logits_base() -> u32 { return shape.token_count + 1u; }

@compute @workgroup_size(256, 1, 1)
fn loss_per_token_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let token = gid.x;
    if (token >= shape.token_count) { return; }
    var max_logit = -3.4028234663852886e38;
    for (var v = 0u; v < shape.vocab_size; v = v + 1u) {
        max_logit = max(max_logit, inputs[logits_base() + token * shape.vocab_size + v]);
    }
    var sum_exp = 0.0;
    for (var v = 0u; v < shape.vocab_size; v = v + 1u) {
        sum_exp = sum_exp + exp(inputs[logits_base() + token * shape.vocab_size + v] - max_logit);
    }
    let target_id = u32(inputs[targets_base() + token]);
    let target_logit = inputs[logits_base() + token * shape.vocab_size + target_id];
    let loss = log(sum_exp) + max_logit - target_logit;
    outputs[token] = loss;
    scratch[token] = loss;
    let grad_scale = 1.0 / f32(shape.token_count);
    for (var v = 0u; v < shape.vocab_size; v = v + 1u) {
        let p = exp(inputs[logits_base() + token * shape.vocab_size + v] - max_logit) / sum_exp;
        let y = select(0.0, 1.0, v == target_id);
        outputs[grad_logits_base() + token * shape.vocab_size + v] = (p - y) * grad_scale;
    }
}

@compute @workgroup_size(256, 1, 1)
fn loss_reduce_partial_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let chunk = gid.x;
    let start = chunk * 256u;
    if (start >= shape.token_count) { return; }
    var sum = 0.0;
    for (var i = 0u; i < 256u; i = i + 1u) {
        let idx = start + i;
        if (idx < shape.token_count) { sum = sum + scratch[idx]; }
    }
    scratch[partial_base() + chunk] = sum;
}

@compute @workgroup_size(1, 1, 1)
fn loss_reduce_final_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let chunks = (shape.token_count + 255u) / 256u;
    var sum = 0.0;
    for (var c = 0u; c < chunks; c = c + 1u) {
        sum = sum + scratch[partial_base() + c];
    }
    outputs[shape.token_count] = sum / f32(shape.token_count);
}
