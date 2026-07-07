struct Shape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    chunks_per_batch: u32,
    chunk_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> core_inputs: array<f32>;
@group(0) @binding(2) var<storage, read> next_u: array<f32>;
@group(0) @binding(3) var<storage, read> next_memory_outputs: array<f32>;
@group(0) @binding(4) var<storage, read_write> solve_state: array<f32>;

fn n3() -> u32 { return shape.batch_size * shape.seq_len * shape.d_model; }
fn elems_per_batch() -> u32 { return shape.seq_len * shape.d_model; }
fn prev_memory_base() -> u32 { return 0u; }
fn lowest_u_base() -> u32 { return prev_memory_base() + n3(); }
fn lowest_memory_base() -> u32 { return lowest_u_base() + n3(); }
fn lowest_abs_base() -> u32 { return lowest_memory_base() + n3(); }
fn lowest_step_base() -> u32 { return lowest_abs_base() + shape.batch_size; }
fn partial_base() -> u32 { return lowest_step_base() + shape.batch_size; }
fn take_flag_base() -> u32 { return partial_base() + shape.batch_size * shape.chunks_per_batch; }
fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }

var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn solve_residual_partial_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let b = gid.y;
    let chunk = gid.z;
    let lane = lid.x;
    if (b >= shape.batch_size || chunk >= shape.chunks_per_batch) { return; }
    let local_flat = chunk * shape.chunk_size + lane;
    var sum_sq = 0.0;
    if (lane < shape.chunk_size && local_flat < elems_per_batch()) {
        let off = b * elems_per_batch() + local_flat;
        let du = next_u[off] - core_inputs[off];
        let dm = next_memory_outputs[off] - solve_state[prev_memory_base() + off];
        sum_sq = du * du + dm * dm;
    }
    partial[lane] = sum_sq;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (lane < stride) {
            partial[lane] = partial[lane] + partial[lane + stride];
        }
        workgroupBarrier();
        if (stride == 1u) { break; }
        stride = stride / 2u;
    }

    if (lane == 0u) {
        solve_state[partial_base() + b * shape.chunks_per_batch + chunk] = partial[0];
    }
}

@compute @workgroup_size(1, 1, 1)
fn solve_update_lowest_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= shape.batch_size) { return; }
    var sum_sq = 0.0;
    for (var chunk = 0u; chunk < shape.chunks_per_batch; chunk = chunk + 1u) {
        sum_sq = sum_sq + solve_state[partial_base() + b * shape.chunks_per_batch + chunk];
    }
    let residual = sqrt(sum_sq);
    if (residual < solve_state[lowest_abs_base() + b]) {
        solve_state[lowest_abs_base() + b] = residual;
        solve_state[lowest_step_base() + b] = solve_state[lowest_step_base() + b] + 1.0;
        solve_state[take_flag_base() + b] = 1.0;
    } else {
        solve_state[take_flag_base() + b] = 0.0;
    }
}

@compute @workgroup_size(8, 8, 1)
fn solve_copy_lowest_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_bt = gid.x;
    let d = gid.y;
    if (flat_bt >= shape.batch_size * shape.seq_len || d >= shape.d_model) { return; }
    let b = flat_bt / shape.seq_len;
    if (solve_state[take_flag_base() + b] < 0.5) { return; }
    let t = flat_bt % shape.seq_len;
    let off = idx3(b, t, d);
    solve_state[lowest_u_base() + off] = next_u[off];
    solve_state[lowest_memory_base() + off] = next_memory_outputs[off];
}
