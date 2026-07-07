struct Shape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> core_inputs: array<f32>;
@group(0) @binding(2) var<storage, read> next_u: array<f32>;
@group(0) @binding(3) var<storage, read> next_memory_outputs: array<f32>;
@group(0) @binding(4) var<storage, read_write> solve_state: array<f32>;

fn n3() -> u32 { return shape.batch_size * shape.seq_len * shape.d_model; }
fn prev_memory_base() -> u32 { return 0u; }
fn lowest_u_base() -> u32 { return prev_memory_base() + n3(); }
fn lowest_memory_base() -> u32 { return lowest_u_base() + n3(); }
fn lowest_abs_base() -> u32 { return lowest_memory_base() + n3(); }
fn lowest_step_base() -> u32 { return lowest_abs_base() + shape.batch_size; }
fn idx3(b: u32, t: u32, d: u32) -> u32 { return (b * shape.seq_len + t) * shape.d_model + d; }

@compute @workgroup_size(1, 1, 1)
fn solve_update_lowest_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= shape.batch_size) { return; }
    var sum_sq = 0.0;
    for (var t = 0u; t < shape.seq_len; t = t + 1u) {
        for (var d = 0u; d < shape.d_model; d = d + 1u) {
            let off = idx3(b, t, d);
            let du = next_u[off] - core_inputs[off];
            let dm = next_memory_outputs[off] - solve_state[prev_memory_base() + off];
            sum_sq = sum_sq + du * du + dm * dm;
        }
    }
    let residual = sqrt(sum_sq);
    if (residual < solve_state[lowest_abs_base() + b]) {
        solve_state[lowest_abs_base() + b] = residual;
        solve_state[lowest_step_base() + b] = solve_state[lowest_step_base() + b] + 1.0;
        for (var t = 0u; t < shape.seq_len; t = t + 1u) {
            for (var d = 0u; d < shape.d_model; d = d + 1u) {
                let off = idx3(b, t, d);
                solve_state[lowest_u_base() + off] = next_u[off];
                solve_state[lowest_memory_base() + off] = next_memory_outputs[off];
            }
        }
    }
}
