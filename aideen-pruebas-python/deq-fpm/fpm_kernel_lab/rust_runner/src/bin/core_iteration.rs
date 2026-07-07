use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct TensorEntry {
    file: String,
    shape: Vec<usize>,
    dtype: String,
}
#[derive(Debug, Deserialize)]
struct Meta {
    batch_size: usize,
    seq_len: usize,
    d_model: usize,
    mlp_mult: usize,
    refine_kernel_size: usize,
    deq_beta: f32,
    refine_scale_range: f32,
    memory_scale: f32,
    memory_decay_min: f32,
    memory_decay_max: f32,
    seed: u64,
    #[allow(dead_code)]
    target: String,
    #[allow(dead_code)]
    boundary_mode: String,
}
#[derive(Debug, Deserialize)]
struct Manifest {
    meta: Meta,
    inputs: HashMap<String, TensorEntry>,
    weights: HashMap<String, TensorEntry>,
    reference: HashMap<String, TensorEntry>,
}

struct Fixture {
    manifest: Manifest,
    tensors: HashMap<String, Vec<f32>>,
}

fn elem_count(shape: &[usize]) -> usize {
    shape.iter().product()
}
fn get<'a>(map: &'a HashMap<String, TensorEntry>, key: &str) -> Result<&'a TensorEntry> {
    map.get(key).with_context(|| format!("missing {key}"))
}
fn expect_shape(entry: &TensorEntry, key: &str, expected: &[usize]) -> Result<()> {
    if entry.shape != expected {
        bail!(
            "{key} shape mismatch: expected {:?}, got {:?}",
            expected,
            entry.shape
        );
    }
    Ok(())
}
fn load_f32(dir: &Path, entry: &TensorEntry) -> Result<Vec<f32>> {
    if entry.dtype != "f32" {
        bail!("unsupported dtype {}", entry.dtype);
    }
    let bytes = fs::read(dir.join(&entry.file)).with_context(|| format!("read {}", entry.file))?;
    if bytes.len() % 4 != 0 {
        bail!("bad f32 byte len for {}", entry.file);
    }
    let out: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if out.len() != elem_count(&entry.shape) {
        bail!("shape mismatch for {}", entry.file);
    }
    Ok(out)
}
fn idx3(b: usize, t: usize, d: usize, seq_len: usize, d_model: usize) -> usize {
    (b * seq_len + t) * d_model + d
}
fn idx2(row: usize, col: usize, cols: usize) -> usize {
    row * cols + col
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}
fn erff_precise(a: f32) -> f32 {
    let t = a.abs();
    let s = a * a;
    if t > 1.0 {
        let mut r = 2.589_076_8e-5_f32;
        r = r * t + -5.648_746_2e-4;
        let mut u = 5.667_955_6e-3_f32;
        u = u * t + -3.517_598_3e-2;
        r = r * s + u;
        r = r * t + 1.543_293_9e-1;
        r = r * t + 9.156_747_5e-1;
        r = r * t + 6.284_595_1e-1;
        r = r * t + t;
        let tail = 1.0 - (-r).exp2();
        if a < 0.0 {
            -tail
        } else {
            tail
        }
    } else {
        let mut r = -5.588_531_5e-4_f32;
        r = r * s + 4.907_355_6e-3;
        r = r * s + -2.670_306_5e-2;
        r = r * s + 1.127_992_2e-1;
        r = r * s + -3.761_230_1e-1;
        r = r * s + 1.283_791_2e-1;
        r * a + a
    }
}
fn gelu_exact_like(x: f32) -> f32 {
    0.5 * x * (1.0 + erff_precise(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn rms_norm(
    input: &[f32],
    bsz: usize,
    seq_len: usize,
    d_model: usize,
    weight: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0; input.len()];
    for b in 0..bsz {
        for t in 0..seq_len {
            let mut sum = 0.0;
            for d in 0..d_model {
                let v = input[idx3(b, t, d, seq_len, d_model)];
                sum += v * v;
            }
            let inv = (sum / d_model as f32 + 1.0e-6).sqrt().recip();
            for d in 0..d_model {
                let mut v = input[idx3(b, t, d, seq_len, d_model)] * inv;
                if let Some(w) = weight {
                    v *= w[d];
                }
                out[idx3(b, t, d, seq_len, d_model)] = v;
            }
        }
    }
    out
}
fn linear(
    input: &[f32],
    bsz: usize,
    seq_len: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0; bsz * seq_len * out_dim];
    for b in 0..bsz {
        for t in 0..seq_len {
            for row in 0..out_dim {
                let mut acc = bias.map(|x| x[row]).unwrap_or(0.0);
                for col in 0..in_dim {
                    acc += weight[idx2(row, col, in_dim)] * input[(b * seq_len + t) * in_dim + col];
                }
                out[(b * seq_len + t) * out_dim + row] = acc;
            }
        }
    }
    out
}
fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}
fn causal_depthwise(
    input: &[f32],
    bsz: usize,
    seq_len: usize,
    d_model: usize,
    weight: &[f32],
    kernel: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; input.len()];
    for b in 0..bsz {
        for t in 0..seq_len {
            for d in 0..d_model {
                let mut acc = 0.0;
                for k in 0..kernel {
                    let src_t = t as isize - (kernel - 1 - k) as isize;
                    if src_t >= 0 {
                        acc += input[idx3(b, src_t as usize, d, seq_len, d_model)]
                            * weight[(d * kernel) + k];
                    }
                }
                out[idx3(b, t, d, seq_len, d_model)] = acc;
            }
        }
    }
    out
}

fn memory_scan(f: &Fixture) -> (Vec<f32>, Vec<f32>) {
    let m = &f.manifest.meta;
    let bsz = m.batch_size;
    let seq_len = m.seq_len;
    let d_model = m.d_model;
    let u = &f.tensors["u"];
    let proposal = &f.tensors["proposal"];
    let context = &f.tensors["context"];
    let boundary = &f.tensors["memory_boundary"];
    let source = add(
        &rms_norm(&add(proposal, u), bsz, seq_len, d_model, None),
        &rms_norm(context, bsz, seq_len, d_model, None),
    );
    let key_raw = linear(
        &source,
        bsz,
        seq_len,
        d_model,
        &f.tensors["memory_key_weight"],
        d_model,
        None,
    );
    let value_raw = linear(
        &source,
        bsz,
        seq_len,
        d_model,
        &f.tensors["memory_value_weight"],
        d_model,
        None,
    );
    let decay_raw = linear(
        &source,
        bsz,
        seq_len,
        d_model,
        &f.tensors["memory_decay_weight"],
        d_model,
        None,
    );
    let gate_raw = linear(
        &source,
        bsz,
        seq_len,
        d_model,
        &f.tensors["memory_gate_weight"],
        d_model,
        Some(&f.tensors["memory_gate_bias"]),
    );
    let write_scale = sigmoid(f.tensors["memory_write_scale_logit"][0]);
    let mut read_seq = vec![0.0; bsz * seq_len * d_model];
    let mut memory_seq = vec![0.0; bsz * seq_len * d_model];
    for b in 0..bsz {
        let mut state = boundary[b * d_model..(b + 1) * d_model].to_vec();
        for t in 0..seq_len {
            for d in 0..d_model {
                let off = idx3(b, t, d, seq_len, d_model);
                let decay = m.memory_decay_min
                    + (m.memory_decay_max - m.memory_decay_min) * sigmoid(decay_raw[off]);
                state[d] =
                    decay * state[d] + write_scale * softplus(key_raw[off]) * value_raw[off].tanh();
                memory_seq[off] = state[d];
            }
            let state_norm = rms_norm(&state, 1, 1, d_model, Some(&f.tensors["norm_mem_weight"]));
            let read_raw = linear(
                &state_norm,
                1,
                1,
                d_model,
                &f.tensors["memory_out_weight"],
                d_model,
                None,
            );
            for d in 0..d_model {
                let off = idx3(b, t, d, seq_len, d_model);
                read_seq[off] = m.memory_scale * sigmoid(gate_raw[off]) * read_raw[d];
            }
        }
    }
    (read_seq, memory_seq)
}

fn core_iteration(f: &Fixture) -> (Vec<f32>, Vec<f32>) {
    let m = &f.manifest.meta;
    let b = m.batch_size;
    let t = m.seq_len;
    let d = m.d_model;
    let hidden = m.mlp_mult * d;
    let u = &f.tensors["u"];
    let proposal = &f.tensors["proposal"];
    let x = &f.tensors["x"];
    let context = &f.tensors["context"];
    let un = rms_norm(u, b, t, d, Some(&f.tensors["norm_u_weight"]));
    let pn = rms_norm(proposal, b, t, d, Some(&f.tensors["norm_p_weight"]));
    let xn = rms_norm(x, b, t, d, Some(&f.tensors["norm_x_weight"]));
    let (memory_read, memory_seq) = memory_scan(f);
    let u_local = causal_depthwise(
        &un,
        b,
        t,
        d,
        &f.tensors["u_conv_weight"],
        m.refine_kernel_size,
    );
    let u_branch = linear(
        &add(&un, &u_local),
        b,
        t,
        d,
        &f.tensors["u_proj_weight"],
        d,
        None,
    );
    let p_branch = linear(&pn, b, t, d, &f.tensors["p_proj_weight"], d, None);
    let x_branch = linear(&xn, b, t, d, &f.tensors["x_proj_weight"], d, None);
    let h = add(
        &add(
            &rms_norm(&u_branch, b, t, d, None),
            &rms_norm(&p_branch, b, t, d, None),
        ),
        &add(
            &rms_norm(&x_branch, b, t, d, None),
            &rms_norm(context, b, t, d, None),
        ),
    );
    let mut mlp0 = linear(
        &h,
        b,
        t,
        d,
        &f.tensors["refine_mlp_0_weight"],
        hidden,
        Some(&f.tensors["refine_mlp_0_bias"]),
    );
    for v in &mut mlp0 {
        *v = gelu_exact_like(*v);
    }
    let raw = linear(
        &mlp0,
        b,
        t,
        hidden,
        &f.tensors["refine_mlp_2_weight"],
        d,
        Some(&f.tensors["refine_mlp_2_bias"]),
    );
    let mut h_mean = vec![0.0; b * d];
    for bi in 0..b {
        for di in 0..d {
            let mut acc = 0.0;
            for ti in 0..t {
                acc += h[idx3(bi, ti, di, t, d)];
            }
            h_mean[bi * d + di] = acc / t as f32;
        }
    }
    let channel_logits = linear(
        &h_mean,
        b,
        1,
        d,
        &f.tensors["dynamic_channel_scale_weight"],
        d,
        Some(&f.tensors["dynamic_channel_scale_bias"]),
    );
    let lam = sigmoid(f.tensors["lambda_logit"][0]);
    let base_scale = sigmoid(f.tensors["scale_logit"][0]);
    let mut u_next = vec![0.0; u.len()];
    for bi in 0..b {
        for ti in 0..t {
            let mut raw_sum = 0.0;
            for di in 0..d {
                let rv = raw[idx3(bi, ti, di, t, d)];
                raw_sum += rv * rv;
            }
            let raw_rms = (raw_sum / d as f32).sqrt().max(1.0e-6);
            for di in 0..d {
                let off = idx3(bi, ti, di, t, d);
                let scale_factor = (1.0 - m.refine_scale_range)
                    + (2.0 * m.refine_scale_range * sigmoid(channel_logits[bi * d + di]));
                let candidate = lam * u[off]
                    + (base_scale * scale_factor) * (raw[off] / raw_rms)
                    + memory_read[off];
                u_next[off] = (1.0 - m.deq_beta) * u[off] + m.deq_beta * candidate;
            }
        }
    }
    (u_next, memory_seq)
}

fn compare(name: &str, got: &[f32], reference: &[f32], atol: f32, rtol: f32) -> bool {
    let mut max = 0.0f32;
    let mut max_i = 0usize;
    let mut sum = 0.0f32;
    let mut ok = true;
    for (i, (a, b)) in got.iter().zip(reference).enumerate() {
        let diff = *a - *b;
        let ad = diff.abs();
        if ad > max {
            max = ad;
            max_i = i;
        }
        sum += diff * diff;
        ok &= ad <= atol + rtol * b.abs();
    }
    println!(
        "{name}_ok={} {name}_max_abs={:.8e} {name}_rms={:.8e} {name}_max_index={}",
        ok as u8,
        max,
        (sum / got.len().max(1) as f32).sqrt(),
        max_i
    );
    ok
}

fn load_fixture(dir: &Path) -> Result<Fixture> {
    let manifest: Manifest = serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)?;
    let b = manifest.meta.batch_size;
    let t = manifest.meta.seq_len;
    let d = manifest.meta.d_model;
    let hidden = manifest.meta.mlp_mult * d;
    for key in ["u", "proposal", "x", "context"] {
        expect_shape(get(&manifest.inputs, key)?, key, &[b, t, d])?;
    }
    expect_shape(
        get(&manifest.inputs, "memory_boundary")?,
        "memory_boundary",
        &[b, d],
    )?;
    for key in [
        "norm_u_weight",
        "norm_p_weight",
        "norm_x_weight",
        "norm_mem_weight",
    ] {
        expect_shape(get(&manifest.weights, key)?, key, &[d])?;
    }
    expect_shape(
        get(&manifest.weights, "u_conv_weight")?,
        "u_conv_weight",
        &[d, 1, manifest.meta.refine_kernel_size],
    )?;
    for key in [
        "u_proj_weight",
        "p_proj_weight",
        "x_proj_weight",
        "memory_key_weight",
        "memory_value_weight",
        "memory_decay_weight",
        "memory_gate_weight",
        "memory_out_weight",
        "dynamic_channel_scale_weight",
    ] {
        expect_shape(get(&manifest.weights, key)?, key, &[d, d])?;
    }
    expect_shape(
        get(&manifest.weights, "dynamic_channel_scale_bias")?,
        "dynamic_channel_scale_bias",
        &[d],
    )?;
    expect_shape(
        get(&manifest.weights, "memory_gate_bias")?,
        "memory_gate_bias",
        &[d],
    )?;
    expect_shape(
        get(&manifest.weights, "refine_mlp_0_weight")?,
        "refine_mlp_0_weight",
        &[hidden, d],
    )?;
    expect_shape(
        get(&manifest.weights, "refine_mlp_0_bias")?,
        "refine_mlp_0_bias",
        &[hidden],
    )?;
    expect_shape(
        get(&manifest.weights, "refine_mlp_2_weight")?,
        "refine_mlp_2_weight",
        &[d, hidden],
    )?;
    expect_shape(
        get(&manifest.weights, "refine_mlp_2_bias")?,
        "refine_mlp_2_bias",
        &[d],
    )?;
    for key in [
        "lambda_logit",
        "scale_logit",
        "memory_write_scale_logit",
        "deq_beta",
        "refine_scale_range",
    ] {
        expect_shape(get(&manifest.weights, key)?, key, &[1])?;
    }
    expect_shape(get(&manifest.reference, "u_next")?, "u_next", &[b, t, d])?;
    expect_shape(
        get(&manifest.reference, "memory_seq")?,
        "memory_seq",
        &[b, t, d],
    )?;
    let mut tensors = HashMap::new();
    for (key, entry) in manifest
        .inputs
        .iter()
        .chain(manifest.weights.iter())
        .chain(manifest.reference.iter())
    {
        tensors.insert(key.clone(), load_f32(dir, entry)?);
    }
    Ok(Fixture { manifest, tensors })
}

fn main() -> Result<()> {
    let fixture_dir = PathBuf::from(
        env::args()
            .nth(1)
            .unwrap_or_else(|| "../fixtures/fpm_core_iteration".into()),
    );
    let f = load_fixture(&fixture_dir)?;
    println!(
        "core_iteration_cpu fixture={} seed={} batch={} seq_len={} d_model={}",
        fixture_dir.display(),
        f.manifest.meta.seed,
        f.manifest.meta.batch_size,
        f.manifest.meta.seq_len,
        f.manifest.meta.d_model
    );
    let (u_next, memory_seq) = core_iteration(&f);
    let ok_u = compare("cpu_u_next", &u_next, &f.tensors["u_next"], 1e-5, 1e-4);
    let ok_m = compare(
        "cpu_memory_seq",
        &memory_seq,
        &f.tensors["memory_seq"],
        1e-5,
        1e-4,
    );
    if !(ok_u && ok_m) {
        bail!("core iteration CPU validation failed");
    }
    Ok(())
}
