struct Shape {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> input_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_erf: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_gelu: array<f32>;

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
    let inv_sqrt2 = 0.70710678118654752440;
    return 0.5 * x * (1.0 + erff_precise(x * inv_sqrt2));
}

@compute @workgroup_size(256, 1, 1)
fn erf_gelu_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= shape.n) { return; }
    let x = input_x[i];
    let z = x * 0.70710678118654752440;
    output_erf[i] = erff_precise(z);
    output_gelu[i] = gelu_exact_like(x);
}
