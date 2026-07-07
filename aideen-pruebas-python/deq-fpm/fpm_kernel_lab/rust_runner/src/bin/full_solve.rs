use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MemoryShape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    _pad0: u32,
    memory_scale: f32,
    decay_min: f32,
    decay_max: f32,
    write_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CoreShape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    hidden_dim: u32,
    kernel_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    deq_beta: f32,
    refine_scale_range: f32,
    _pad3: f32,
    _pad4: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SolveShape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    chunks_per_batch: u32,
    chunk_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContextShape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProposalShape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    hidden_dim: u32,
    kernel_size: u32,
    vocab_size: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LogitsShape {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LossShape {
    batch_size: u32,
    seq_len: u32,
    vocab_size: u32,
    token_count: u32,
}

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
    vocab_size: usize,
    mlp_mult: usize,
    proposal_kernel_size: usize,
    refine_kernel_size: usize,
    deq_beta: f32,
    deq_iters: usize,
    refine_scale_range: f32,
    memory_scale: f32,
    memory_decay_min: f32,
    memory_decay_max: f32,
    seed: u64,
    phantom_steps: Option<usize>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackwardMode {
    Eval,
    Phantom1,
    PhantomK,
    IftPicard,
}

impl BackwardMode {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "eval" => Ok(Self::Eval),
            "phantom_1" => Ok(Self::Phantom1),
            "phantom_k" => Ok(Self::PhantomK),
            "ift_picard" => Ok(Self::IftPicard),
            _ => bail!("unknown --backward-mode {value}"),
        }
    }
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

fn checked_product(values: &[usize], name: &str) -> Result<usize> {
    values.iter().try_fold(1usize, |acc, v| {
        acc.checked_mul(*v)
            .with_context(|| format!("{name} overflows usize"))
    })
}

fn bytes_len_f32(len: usize, name: &str) -> Result<u64> {
    u64::try_from(
        len.checked_mul(4)
            .with_context(|| format!("{name} bytes overflow"))?,
    )
    .context("u64 bytes")
}

fn binding_size(bytes: u64, name: &str) -> Result<NonZeroU64> {
    NonZeroU64::new(bytes).with_context(|| format!("{name} binding size is zero"))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn load_fixture(dir: &Path) -> Result<Fixture> {
    let manifest: Manifest = serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)?;
    let b = manifest.meta.batch_size;
    let t = manifest.meta.seq_len;
    let d = manifest.meta.d_model;
    let hidden = manifest.meta.mlp_mult * d;
    let vocab = manifest.meta.vocab_size;
    let proposal_kernel = manifest.meta.proposal_kernel_size;
    if b == 0 || t == 0 || d == 0 {
        bail!("batch_size, seq_len, and d_model must be non-zero");
    }
    checked_product(&[b, t, d], "B*T*D")?;
    checked_product(&[d, d], "D*D")?;

    expect_shape(get(&manifest.inputs, "tokens")?, "tokens", &[b, t])?;
    expect_shape(get(&manifest.inputs, "targets")?, "targets", &[b, t])?;
    expect_shape(
        get(&manifest.inputs, "memory_boundary")?,
        "memory_boundary",
        &[b, d],
    )?;
    expect_shape(
        get(&manifest.weights, "embedding_weight")?,
        "embedding_weight",
        &[vocab, d],
    )?;
    for key in [
        "proposal_norm_weight",
        "proposal_out_norm_weight",
        "final_norm_weight",
    ] {
        expect_shape(get(&manifest.weights, key)?, key, &[d])?;
    }
    expect_shape(
        get(&manifest.weights, "proposal_conv_weight")?,
        "proposal_conv_weight",
        &[d, proposal_kernel],
    )?;
    expect_shape(
        get(&manifest.weights, "proposal_point_weight")?,
        "proposal_point_weight",
        &[d, d],
    )?;
    expect_shape(
        get(&manifest.weights, "proposal_mlp_0_weight")?,
        "proposal_mlp_0_weight",
        &[hidden, d],
    )?;
    expect_shape(
        get(&manifest.weights, "proposal_mlp_0_bias")?,
        "proposal_mlp_0_bias",
        &[hidden],
    )?;
    expect_shape(
        get(&manifest.weights, "proposal_mlp_2_weight")?,
        "proposal_mlp_2_weight",
        &[d, hidden],
    )?;
    expect_shape(
        get(&manifest.weights, "proposal_mlp_2_bias")?,
        "proposal_mlp_2_bias",
        &[d],
    )?;
    for key in [
        "memory_key_weight",
        "memory_value_weight",
        "memory_decay_weight",
        "memory_gate_weight",
        "memory_out_weight",
        "u_proj_weight",
        "p_proj_weight",
        "x_proj_weight",
        "dynamic_channel_scale_weight",
    ] {
        expect_shape(get(&manifest.weights, key)?, key, &[d, d])?;
    }
    for key in [
        "memory_gate_bias",
        "norm_mem_weight",
        "norm_u_weight",
        "norm_p_weight",
        "norm_x_weight",
        "dynamic_channel_scale_bias",
        "core_time_mix_k",
        "core_time_mix_v",
        "core_time_mix_r",
        "core_time_mix_a",
        "core_decay_logit",
    ] {
        expect_shape(get(&manifest.weights, key)?, key, &[d])?;
    }
    for key in [
        "core_key_weight",
        "core_value_weight",
        "core_receptance_weight",
        "core_decay_weight",
        "core_out_weight",
    ] {
        expect_shape(get(&manifest.weights, key)?, key, &[d, d])?;
    }
    expect_shape(
        get(&manifest.weights, "core_kv_scale_logit")?,
        "core_kv_scale_logit",
        &[1],
    )?;
    expect_shape(
        get(&manifest.weights, "u_conv_weight")?,
        "u_conv_weight",
        &[d, 1, manifest.meta.refine_kernel_size],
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
    for key in ["memory_write_scale_logit", "lambda_logit", "scale_logit"] {
        expect_shape(get(&manifest.weights, key)?, key, &[1])?;
    }
    for key in [
        "x",
        "proposal",
        "context",
        "z_star",
        "u_star",
        "memory_seq_star",
    ] {
        expect_shape(get(&manifest.reference, key)?, key, &[b, t, d])?;
    }
    expect_shape(
        get(&manifest.reference, "logits")?,
        "logits",
        &[b, t, vocab],
    )?;
    expect_shape(
        get(&manifest.reference, "loss_per_token")?,
        "loss_per_token",
        &[b, t],
    )?;
    expect_shape(get(&manifest.reference, "loss")?, "loss", &[1])?;
    for key in ["train_u_star", "train_memory_seq_star", "train_z_star"] {
        if let Some(entry) = manifest.reference.get(key) {
            expect_shape(entry, key, &[b, t, d])?;
        }
    }
    if let Some(entry) = manifest.reference.get("train_logits") {
        expect_shape(entry, "train_logits", &[b, t, vocab])?;
    }
    if let Some(entry) = manifest.reference.get("train_loss_per_token") {
        expect_shape(entry, "train_loss_per_token", &[b, t])?;
    }
    if let Some(entry) = manifest.reference.get("train_loss") {
        expect_shape(entry, "train_loss", &[1])?;
    }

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

fn pack_memory_inputs(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    let n3 = f.manifest.meta.batch_size * f.manifest.meta.seq_len * f.manifest.meta.d_model;
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(&f.tensors["memory_boundary"]);
    v
}

fn pack_memory_weights(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    for key in [
        "memory_key_weight",
        "memory_value_weight",
        "memory_decay_weight",
        "memory_gate_weight",
        "memory_gate_bias",
        "memory_out_weight",
        "norm_mem_weight",
    ] {
        v.extend(&f.tensors[key]);
    }
    v
}

fn pack_core_inputs_with_zero_memory(f: &Fixture) -> Vec<f32> {
    let n3 = f.manifest.meta.batch_size * f.manifest.meta.seq_len * f.manifest.meta.d_model;
    let mut v = Vec::new();
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v
}

fn pack_context_inputs(f: &Fixture) -> Vec<f32> {
    let n3 = f.manifest.meta.batch_size * f.manifest.meta.seq_len * f.manifest.meta.d_model;
    let mut v = Vec::new();
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v
}

fn pack_proposal_inputs(f: &Fixture) -> Vec<f32> {
    f.tensors["tokens"].clone()
}

fn pack_proposal_weights(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    for key in [
        "embedding_weight",
        "proposal_norm_weight",
        "proposal_conv_weight",
        "proposal_point_weight",
        "proposal_mlp_0_weight",
        "proposal_mlp_0_bias",
        "proposal_mlp_2_weight",
        "proposal_mlp_2_bias",
        "proposal_out_norm_weight",
    ] {
        v.extend(&f.tensors[key]);
    }
    v
}

fn pack_logits_inputs(f: &Fixture) -> Vec<f32> {
    let n3 = f.manifest.meta.batch_size * f.manifest.meta.seq_len * f.manifest.meta.d_model;
    let mut v = Vec::new();
    v.extend(std::iter::repeat(0.0).take(n3));
    v.extend(std::iter::repeat(0.0).take(n3));
    v
}

fn pack_logits_weights(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    v.extend(&f.tensors["final_norm_weight"]);
    v.extend(&f.tensors["embedding_weight"]);
    v
}

fn pack_loss_inputs(f: &Fixture) -> Vec<f32> {
    let logits_len =
        f.manifest.meta.batch_size * f.manifest.meta.seq_len * f.manifest.meta.vocab_size;
    let mut v = Vec::new();
    v.extend(std::iter::repeat(0.0).take(logits_len));
    v.extend(&f.tensors["targets"]);
    v
}

fn pack_context_weights(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    for key in [
        "norm_p_weight",
        "norm_x_weight",
        "p_proj_weight",
        "x_proj_weight",
        "core_time_mix_k",
        "core_time_mix_v",
        "core_time_mix_r",
        "core_time_mix_a",
        "core_key_weight",
        "core_value_weight",
        "core_receptance_weight",
        "core_decay_weight",
        "core_decay_logit",
        "core_out_weight",
        "core_kv_scale_logit",
    ] {
        v.extend(&f.tensors[key]);
    }
    v
}

fn pack_core_weights(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    for key in [
        "norm_u_weight",
        "norm_p_weight",
        "norm_x_weight",
        "u_conv_weight",
        "u_proj_weight",
        "p_proj_weight",
        "x_proj_weight",
        "refine_mlp_0_weight",
        "refine_mlp_0_bias",
        "refine_mlp_2_weight",
        "refine_mlp_2_bias",
        "lambda_logit",
        "scale_logit",
        "dynamic_channel_scale_weight",
        "dynamic_channel_scale_bias",
    ] {
        v.extend(&f.tensors[key]);
    }
    v
}

fn compare(name: &str, got: &[f32], reference: &[f32], atol: f32, rtol: f32) -> bool {
    let mut max = 0.0f32;
    let mut max_i = 0usize;
    let mut sum = 0.0f32;
    let mut ok = true;
    for (i, (a, b)) in got.iter().zip(reference).enumerate() {
        let d = *a - *b;
        let ad = d.abs();
        if ad > max {
            max = ad;
            max_i = i;
        }
        sum += d * d;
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

fn validate_wgpu_shape(f: &Fixture, limits: &wgpu::Limits) -> Result<()> {
    let b = f.manifest.meta.batch_size;
    let t = f.manifest.meta.seq_len;
    let d = f.manifest.meta.d_model;
    let h = f.manifest.meta.mlp_mult * d;
    let chunk_size = 256usize;
    let chunks_per_batch = checked_product(&[t, d], "T*D")?.div_ceil(chunk_size);
    let n3 = checked_product(&[b, t, d], "B*T*D")?;
    let nd2 = checked_product(&[d, d], "D*D")?;
    for (name, value) in [
        (
            "B*T source/core x",
            checked_product(&[b, t], "B*T")?.div_ceil(8),
        ),
        ("D y/8", d.div_ceil(8)),
        ("D y/64", d.div_ceil(64)),
        ("H y/8", h.div_ceil(8)),
        ("residual chunks y", chunks_per_batch),
    ] {
        if value > limits.max_compute_workgroups_per_dimension as usize {
            bail!(
                "{name}={value} exceeds max_compute_workgroups_per_dimension={}",
                limits.max_compute_workgroups_per_dimension
            );
        }
    }
    let storage_limit = limits.max_storage_buffer_binding_size as u64;
    let memory_inputs = checked_product(&[3, n3], "memory inputs 3*n3")?
        .checked_add(checked_product(&[b, d], "boundary B*D")?)
        .context("memory inputs length overflow")?;
    let memory_weights = checked_product(&[5, nd2], "memory weights 5*D*D")?
        .checked_add(checked_product(&[2, d], "memory vectors 2*D")?)
        .context("memory weights length overflow")?;
    let mlp0 = checked_product(&[h, d], "mlp0")?;
    let mlp2 = checked_product(&[d, h], "mlp2")?;
    let dyn_w = checked_product(&[d, d], "dyn")?;
    let bth = checked_product(&[b, t, h], "B*T*H")?;
    let core_weights = checked_product(&[4, nd2], "core 4*D*D")?
        .checked_add(d * f.manifest.meta.refine_kernel_size)
        .and_then(|v| v.checked_add(mlp0))
        .and_then(|v| v.checked_add(h))
        .and_then(|v| v.checked_add(mlp2))
        .and_then(|v| v.checked_add(d))
        .and_then(|v| v.checked_add(2))
        .and_then(|v| v.checked_add(dyn_w))
        .and_then(|v| v.checked_add(d))
        .context("core weights length overflow")?;
    let core_scratch = checked_product(&[8, n3], "8*n3")?
        .checked_add(checked_product(&[b, d], "B*D")?)
        .and_then(|v| v.checked_add(bth))
        .and_then(|v| v.checked_add(n3))
        .context("core scratch length overflow")?;
    let context_weights = checked_product(&[7, nd2], "context weights 7*D*D")?
        .checked_add(checked_product(&[7, d], "context vectors 7*D")?)
        .and_then(|v| v.checked_add(1))
        .context("context weights length overflow")?;
    let b_chunks = checked_product(&[b, chunks_per_batch], "B*chunks")?;
    let solve_state_len = checked_product(&[3, n3], "solve 3*n3")?
        .checked_add(2 * b)
        .and_then(|v| v.checked_add(b_chunks))
        .and_then(|v| v.checked_add(b))
        .context("solve_state length overflow")?;
    for (name, len) in [
        ("memory_inputs", memory_inputs),
        ("memory_weights", memory_weights),
        ("memory_scratch", 5 * n3),
        ("memory_outputs", 2 * n3),
        ("core_inputs", 5 * n3),
        ("core_weights", core_weights),
        ("core_scratch", core_scratch),
        ("core_outputs", n3),
        ("context_inputs", 2 * n3),
        ("context_weights", context_weights),
        ("context_scratch", 7 * n3),
        ("context_outputs", n3),
        ("solve_state", solve_state_len),
    ] {
        let bytes = bytes_len_f32(len, name)?;
        if bytes > storage_limit {
            bail!("{name} buffer {bytes} bytes exceeds max_storage_buffer_binding_size={storage_limit}");
        }
    }
    Ok(())
}

async fn run_wgpu(
    f: &Fixture,
    repeat: usize,
    backward_mode: BackwardMode,
    phantom_steps: usize,
) -> Result<(
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
)> {
    let b = u32::try_from(f.manifest.meta.batch_size).context("batch u32")?;
    let t = u32::try_from(f.manifest.meta.seq_len).context("seq u32")?;
    let d = u32::try_from(f.manifest.meta.d_model).context("d u32")?;
    let h = u32::try_from(f.manifest.meta.mlp_mult * f.manifest.meta.d_model).context("h u32")?;
    let k = u32::try_from(f.manifest.meta.refine_kernel_size).context("kernel u32")?;
    let proposal_k =
        u32::try_from(f.manifest.meta.proposal_kernel_size).context("proposal kernel u32")?;
    let vocab = u32::try_from(f.manifest.meta.vocab_size).context("vocab u32")?;
    let chunk_size = 256usize;
    let chunks_per_batch =
        checked_product(&[f.manifest.meta.seq_len, f.manifest.meta.d_model], "T*D")?
            .div_ceil(chunk_size);
    let chunks_per_batch_u32 = u32::try_from(chunks_per_batch).context("chunks u32")?;
    let n3 = (b * t * d) as usize;
    let nh3 = (b * t * h) as usize;
    let nbd = (b * d) as usize;
    if backward_mode == BackwardMode::IftPicard {
        bail!("--backward-mode ift_picard is reserved for the future adjoint implementation; it is not a faithful migration of the current Python lab default");
    }
    let effective_phantom_steps = match backward_mode {
        BackwardMode::Eval => 0,
        BackwardMode::Phantom1 => 1,
        BackwardMode::PhantomK => phantom_steps.max(1),
        BackwardMode::IftPicard => unreachable!(),
    };

    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .context("request adapter")?;
    validate_wgpu_shape(f, &adapter.limits())?;
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("fpm-core-step-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        )
        .await?;

    let memory_shape = MemoryShape {
        batch_size: b,
        seq_len: t,
        d_model: d,
        _pad0: 0,
        memory_scale: f.manifest.meta.memory_scale,
        decay_min: f.manifest.meta.memory_decay_min,
        decay_max: f.manifest.meta.memory_decay_max,
        write_scale: sigmoid(f.tensors["memory_write_scale_logit"][0]),
    };
    let core_shape = CoreShape {
        batch_size: b,
        seq_len: t,
        d_model: d,
        hidden_dim: h,
        kernel_size: k,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
        deq_beta: f.manifest.meta.deq_beta,
        refine_scale_range: f.manifest.meta.refine_scale_range,
        _pad3: 0.0,
        _pad4: 0.0,
    };
    let solve_shape = SolveShape {
        batch_size: b,
        seq_len: t,
        d_model: d,
        chunks_per_batch: chunks_per_batch_u32,
        chunk_size: u32::try_from(chunk_size).context("chunk u32")?,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let context_shape = ContextShape {
        batch_size: b,
        seq_len: t,
        d_model: d,
        _pad0: 0,
    };
    let logits_shape = LogitsShape {
        batch_size: b,
        seq_len: t,
        d_model: d,
        vocab_size: vocab,
    };
    let loss_shape = LossShape {
        batch_size: b,
        seq_len: t,
        vocab_size: vocab,
        token_count: b * t,
    };
    let proposal_shape = ProposalShape {
        batch_size: b,
        seq_len: t,
        d_model: d,
        hidden_dim: h,
        kernel_size: proposal_k,
        vocab_size: vocab,
        _pad0: 0,
        _pad1: 0,
    };

    let memory_inputs = pack_memory_inputs(f);
    let memory_weights = pack_memory_weights(f);
    let context_inputs = pack_context_inputs(f);
    let context_weights = pack_context_weights(f);
    let proposal_inputs = pack_proposal_inputs(f);
    let proposal_weights = pack_proposal_weights(f);
    let logits_inputs = pack_logits_inputs(f);
    let logits_weights = pack_logits_weights(f);
    let loss_inputs = pack_loss_inputs(f);
    let memory_scratch = vec![0.0f32; 5 * n3];
    let memory_outputs = vec![0.0f32; 2 * n3];
    let context_scratch = vec![0.0f32; 7 * n3];
    let context_outputs = vec![0.0f32; n3];
    let proposal_scratch = vec![0.0f32; 4 * n3 + nh3];
    let proposal_outputs = vec![0.0f32; 2 * n3];
    let logits_scratch = vec![0.0f32; 2 * n3];
    let logits_outputs = vec![0.0f32; (b * t * vocab) as usize];
    let loss_chunks = ((b * t) as usize).div_ceil(256);
    let loss_scratch = vec![0.0f32; (b * t) as usize + loss_chunks];
    let loss_outputs = vec![0.0f32; (b * t) as usize + 1];
    let core_inputs = pack_core_inputs_with_zero_memory(f);
    let core_weights = pack_core_weights(f);
    let core_scratch_len = checked_product(&[8, n3], "8*n3")?
        .checked_add(nbd)
        .context("scratch + nbd")?
        .checked_add(nh3)
        .context("scratch + nh3")?
        .checked_add(n3)
        .context("scratch + raw")?;
    let core_scratch = vec![0.0f32; core_scratch_len];
    let core_outputs = vec![0.0f32; n3];
    let lowest_abs = vec![f32::INFINITY; b as usize];
    let lowest_step = vec![0.0f32; b as usize];
    let mut solve_state = Vec::new();
    solve_state.extend(std::iter::repeat(0.0).take(n3)); // previous memory_seq
    solve_state.extend(std::iter::repeat(0.0).take(n3)); // lowest u
    solve_state.extend(std::iter::repeat(0.0).take(n3)); // lowest memory_seq
    solve_state.extend(&lowest_abs);
    solve_state.extend(&lowest_step);
    solve_state.extend(std::iter::repeat(0.0).take((b as usize) * chunks_per_batch));
    solve_state.extend(std::iter::repeat(0.0).take(b as usize));

    let storage_usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let memory_shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("memory-shape"),
        contents: bytemuck::bytes_of(&memory_shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let core_shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-shape"),
        contents: bytemuck::bytes_of(&core_shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let solve_shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("solve-shape"),
        contents: bytemuck::bytes_of(&solve_shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let proposal_shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("proposal-shape"),
        contents: bytemuck::bytes_of(&proposal_shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let logits_shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-shape"),
        contents: bytemuck::bytes_of(&logits_shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let loss_shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-shape"),
        contents: bytemuck::bytes_of(&loss_shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let context_shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("context-shape"),
        contents: bytemuck::bytes_of(&context_shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let memory_inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("memory-inputs"),
        contents: bytemuck::cast_slice(&memory_inputs),
        usage: storage_usage,
    });
    let memory_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("memory-weights"),
        contents: bytemuck::cast_slice(&memory_weights),
        usage: storage_usage,
    });
    let context_inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("context-inputs"),
        contents: bytemuck::cast_slice(&context_inputs),
        usage: storage_usage,
    });
    let context_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("context-weights"),
        contents: bytemuck::cast_slice(&context_weights),
        usage: storage_usage,
    });
    let memory_scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("memory-scratch"),
        contents: bytemuck::cast_slice(&memory_scratch),
        usage: storage_usage,
    });
    let context_scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("context-scratch"),
        contents: bytemuck::cast_slice(&context_scratch),
        usage: storage_usage,
    });
    let context_outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("context-outputs"),
        contents: bytemuck::cast_slice(&context_outputs),
        usage: storage_usage,
    });
    let proposal_inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("proposal-inputs"),
        contents: bytemuck::cast_slice(&proposal_inputs),
        usage: storage_usage,
    });
    let proposal_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("proposal-weights"),
        contents: bytemuck::cast_slice(&proposal_weights),
        usage: storage_usage,
    });
    let proposal_scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("proposal-scratch"),
        contents: bytemuck::cast_slice(&proposal_scratch),
        usage: storage_usage,
    });
    let proposal_outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("proposal-outputs"),
        contents: bytemuck::cast_slice(&proposal_outputs),
        usage: storage_usage,
    });
    let logits_inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-inputs"),
        contents: bytemuck::cast_slice(&logits_inputs),
        usage: storage_usage,
    });
    let logits_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-weights"),
        contents: bytemuck::cast_slice(&logits_weights),
        usage: storage_usage,
    });
    let logits_scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-scratch"),
        contents: bytemuck::cast_slice(&logits_scratch),
        usage: storage_usage,
    });
    let logits_outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-outputs"),
        contents: bytemuck::cast_slice(&logits_outputs),
        usage: storage_usage,
    });
    let loss_inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-inputs"),
        contents: bytemuck::cast_slice(&loss_inputs),
        usage: storage_usage,
    });
    let loss_scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-scratch"),
        contents: bytemuck::cast_slice(&loss_scratch),
        usage: storage_usage,
    });
    let loss_outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-outputs"),
        contents: bytemuck::cast_slice(&loss_outputs),
        usage: storage_usage,
    });
    let memory_outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("memory-outputs"),
        contents: bytemuck::cast_slice(&memory_outputs),
        usage: storage_usage,
    });
    let core_inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-inputs"),
        contents: bytemuck::cast_slice(&core_inputs),
        usage: storage_usage,
    });
    let core_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-weights"),
        contents: bytemuck::cast_slice(&core_weights),
        usage: storage_usage,
    });
    let core_scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-scratch"),
        contents: bytemuck::cast_slice(&core_scratch),
        usage: storage_usage,
    });
    let core_outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-outputs"),
        contents: bytemuck::cast_slice(&core_outputs),
        usage: storage_usage,
    });
    let solve_state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("solve-state"),
        contents: bytemuck::cast_slice(&solve_state),
        usage: storage_usage,
    });
    let memory_inputs_init_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("memory-inputs-init"),
        contents: bytemuck::cast_slice(&memory_inputs),
        usage: wgpu::BufferUsages::COPY_SRC,
    });
    let core_inputs_init_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-inputs-init"),
        contents: bytemuck::cast_slice(&core_inputs),
        usage: wgpu::BufferUsages::COPY_SRC,
    });
    let solve_state_init_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("solve-state-init"),
        contents: bytemuck::cast_slice(&solve_state),
        usage: wgpu::BufferUsages::COPY_SRC,
    });

    let memory_shape_bytes = std::mem::size_of::<MemoryShape>() as u64;
    let core_shape_bytes = std::mem::size_of::<CoreShape>() as u64;
    let context_shape_bytes = std::mem::size_of::<ContextShape>() as u64;
    let proposal_shape_bytes = std::mem::size_of::<ProposalShape>() as u64;
    let logits_shape_bytes = std::mem::size_of::<LogitsShape>() as u64;
    let loss_shape_bytes = std::mem::size_of::<LossShape>() as u64;
    let memory_inputs_bytes = bytes_len_f32(memory_inputs.len(), "memory_inputs")?;
    let memory_weights_bytes = bytes_len_f32(memory_weights.len(), "memory_weights")?;
    let context_inputs_bytes = bytes_len_f32(context_inputs.len(), "context_inputs")?;
    let context_weights_bytes = bytes_len_f32(context_weights.len(), "context_weights")?;
    let proposal_inputs_bytes = bytes_len_f32(proposal_inputs.len(), "proposal_inputs")?;
    let proposal_weights_bytes = bytes_len_f32(proposal_weights.len(), "proposal_weights")?;
    let logits_inputs_bytes = bytes_len_f32(logits_inputs.len(), "logits_inputs")?;
    let logits_weights_bytes = bytes_len_f32(logits_weights.len(), "logits_weights")?;
    let loss_inputs_bytes = bytes_len_f32(loss_inputs.len(), "loss_inputs")?;
    let memory_scratch_bytes = bytes_len_f32(memory_scratch.len(), "memory_scratch")?;
    let context_scratch_bytes = bytes_len_f32(context_scratch.len(), "context_scratch")?;
    let context_outputs_bytes = bytes_len_f32(context_outputs.len(), "context_outputs")?;
    let proposal_scratch_bytes = bytes_len_f32(proposal_scratch.len(), "proposal_scratch")?;
    let proposal_outputs_bytes = bytes_len_f32(proposal_outputs.len(), "proposal_outputs")?;
    let logits_scratch_bytes = bytes_len_f32(logits_scratch.len(), "logits_scratch")?;
    let logits_outputs_bytes = bytes_len_f32(logits_outputs.len(), "logits_outputs")?;
    let loss_scratch_bytes = bytes_len_f32(loss_scratch.len(), "loss_scratch")?;
    let loss_outputs_bytes = bytes_len_f32(loss_outputs.len(), "loss_outputs")?;
    let memory_outputs_bytes = bytes_len_f32(memory_outputs.len(), "memory_outputs")?;
    let core_inputs_bytes = bytes_len_f32(core_inputs.len(), "core_inputs")?;
    let core_weights_bytes = bytes_len_f32(core_weights.len(), "core_weights")?;
    let core_scratch_bytes = bytes_len_f32(core_scratch.len(), "core_scratch")?;
    let core_outputs_bytes = bytes_len_f32(core_outputs.len(), "core_outputs")?;

    let memory_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-memory-scan"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../../../kernels/fpm_memory_scan.wgsl").into(),
        ),
    });
    let core_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-core-refine"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../../../kernels/fpm_core_refine.wgsl").into(),
        ),
    });
    let solve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-solve-control"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../../../kernels/fpm_solve_control.wgsl").into(),
        ),
    });
    let context_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-context"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../../kernels/fpm_context.wgsl").into()),
    });
    let proposal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-proposal"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../../kernels/fpm_proposal.wgsl").into()),
    });
    let logits_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-logits"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../../kernels/fpm_logits.wgsl").into()),
    });
    let loss_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-loss"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../../kernels/fpm_loss.wgsl").into()),
    });

    let make_layout = |label: &str,
                       shape_bytes: u64,
                       inputs_bytes: u64,
                       weights_bytes: u64,
                       scratch_bytes: u64,
                       outputs_bytes: u64|
     -> Result<wgpu::BindGroupLayout> {
        Ok(
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: Some(binding_size(shape_bytes, "shape")?),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: Some(binding_size(inputs_bytes, "inputs")?),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: Some(binding_size(weights_bytes, "weights")?),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: Some(binding_size(scratch_bytes, "scratch")?),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: Some(binding_size(outputs_bytes, "outputs")?),
                        },
                        count: None,
                    },
                ],
            }),
        )
    };
    let memory_layout = make_layout(
        "memory-layout",
        memory_shape_bytes,
        memory_inputs_bytes,
        memory_weights_bytes,
        memory_scratch_bytes,
        memory_outputs_bytes,
    )?;
    let core_layout = make_layout(
        "core-layout",
        core_shape_bytes,
        core_inputs_bytes,
        core_weights_bytes,
        core_scratch_bytes,
        core_outputs_bytes,
    )?;
    let context_layout = make_layout(
        "context-layout",
        context_shape_bytes,
        context_inputs_bytes,
        context_weights_bytes,
        context_scratch_bytes,
        context_outputs_bytes,
    )?;
    let proposal_layout = make_layout(
        "proposal-layout",
        proposal_shape_bytes,
        proposal_inputs_bytes,
        proposal_weights_bytes,
        proposal_scratch_bytes,
        proposal_outputs_bytes,
    )?;
    let logits_layout = make_layout(
        "logits-layout",
        logits_shape_bytes,
        logits_inputs_bytes,
        logits_weights_bytes,
        logits_scratch_bytes,
        logits_outputs_bytes,
    )?;
    let loss_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("loss-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(loss_shape_bytes, "loss-shape")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(loss_inputs_bytes, "loss-inputs")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(loss_scratch_bytes, "loss-scratch")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(loss_outputs_bytes, "loss-outputs")?),
                },
                count: None,
            },
        ],
    });
    let memory_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("memory-pipeline-layout"),
        bind_group_layouts: &[&memory_layout],
        push_constant_ranges: &[],
    });
    let core_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("core-pipeline-layout"),
        bind_group_layouts: &[&core_layout],
        push_constant_ranges: &[],
    });
    let context_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("context-pipeline-layout"),
        bind_group_layouts: &[&context_layout],
        push_constant_ranges: &[],
    });
    let proposal_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("proposal-pipeline-layout"),
        bind_group_layouts: &[&proposal_layout],
        push_constant_ranges: &[],
    });
    let logits_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("logits-pipeline-layout"),
        bind_group_layouts: &[&logits_layout],
        push_constant_ranges: &[],
    });
    let loss_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("loss-pipeline-layout"),
        bind_group_layouts: &[&loss_layout],
        push_constant_ranges: &[],
    });
    let solve_shape_bytes = std::mem::size_of::<SolveShape>() as u64;
    let n3_bytes = bytes_len_f32(n3, "n3")?;
    let solve_state_bytes = bytes_len_f32(solve_state.len(), "solve_state")?;
    let solve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("solve-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(solve_shape_bytes, "solve-shape")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(core_inputs_bytes, "core-inputs")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(n3_bytes, "next-u")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(
                        memory_outputs_bytes,
                        "next-memory-outputs",
                    )?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(solve_state_bytes, "solve-state")?),
                },
                count: None,
            },
        ],
    });
    let solve_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("solve-pipeline-layout"),
        bind_group_layouts: &[&solve_layout],
        push_constant_ranges: &[],
    });
    let make_memory_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&memory_pipeline_layout),
            module: &memory_shader,
            entry_point: entry,
        })
    };
    let make_core_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&core_pipeline_layout),
            module: &core_shader,
            entry_point: entry,
        })
    };
    let make_context_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&context_pipeline_layout),
            module: &context_shader,
            entry_point: entry,
        })
    };
    let make_proposal_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&proposal_pipeline_layout),
            module: &proposal_shader,
            entry_point: entry,
        })
    };
    let make_logits_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&logits_pipeline_layout),
            module: &logits_shader,
            entry_point: entry,
        })
    };
    let make_loss_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&loss_pipeline_layout),
            module: &loss_shader,
            entry_point: entry,
        })
    };
    let p_mem_source = make_memory_pipeline("fpm_source_main");
    let p_mem_project = make_memory_pipeline("fpm_project_main");
    let p_mem_scan = make_memory_pipeline("fpm_scan_main");
    let p_mem_read = make_memory_pipeline("fpm_read_main");
    let p_core_norm = make_core_pipeline("core_norm_main");
    let p_core_local = make_core_pipeline("core_u_local_main");
    let p_core_branch = make_core_pipeline("core_branch_main");
    let p_core_h = make_core_pipeline("core_h_main");
    let p_core_h_mean = make_core_pipeline("core_h_mean_main");
    let p_core_mlp0 = make_core_pipeline("core_mlp0_main");
    let p_core_raw = make_core_pipeline("core_raw_main");
    let p_core_u_next = make_core_pipeline("core_u_next_main");
    let p_context_base = make_context_pipeline("context_base_main");
    let p_context_project = make_context_pipeline("context_project_main");
    let p_context_scan = make_context_pipeline("context_scan_main");
    let p_context_read = make_context_pipeline("context_read_main");
    let p_proposal_embed = make_proposal_pipeline("proposal_embed_norm_main");
    let p_proposal_local = make_proposal_pipeline("proposal_local_main");
    let p_proposal_point_h = make_proposal_pipeline("proposal_point_h_main");
    let p_proposal_mlp0 = make_proposal_pipeline("proposal_mlp0_main");
    let p_proposal_raw = make_proposal_pipeline("proposal_raw_main");
    let p_proposal_out = make_proposal_pipeline("proposal_out_main");
    let p_logits_norm = make_logits_pipeline("logits_norm_main");
    let p_logits_head = make_logits_pipeline("logits_head_main");
    let p_loss_token = make_loss_pipeline("loss_per_token_main");
    let p_loss_partial = make_loss_pipeline("loss_reduce_partial_main");
    let p_loss_final = make_loss_pipeline("loss_reduce_final_main");
    let p_solve_partial = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("solve_residual_partial_main"),
        layout: Some(&solve_pipeline_layout),
        module: &solve_shader,
        entry_point: "solve_residual_partial_main",
    });
    let p_solve_update = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("solve_update_lowest_main"),
        layout: Some(&solve_pipeline_layout),
        module: &solve_shader,
        entry_point: "solve_update_lowest_main",
    });
    let p_solve_copy = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("solve_copy_lowest_main"),
        layout: Some(&solve_pipeline_layout),
        module: &solve_shader,
        entry_point: "solve_copy_lowest_main",
    });

    let memory_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("memory-bind"),
        layout: &memory_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: memory_shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: memory_inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: memory_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: memory_scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: memory_outputs_buf.as_entire_binding(),
            },
        ],
    });
    let core_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("core-bind"),
        layout: &core_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: core_shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: core_inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: core_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: core_scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: core_outputs_buf.as_entire_binding(),
            },
        ],
    });
    let context_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("context-bind"),
        layout: &context_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: context_shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: context_inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: context_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: context_scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: context_outputs_buf.as_entire_binding(),
            },
        ],
    });
    let proposal_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("proposal-bind"),
        layout: &proposal_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: proposal_shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: proposal_inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: proposal_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: proposal_scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: proposal_outputs_buf.as_entire_binding(),
            },
        ],
    });
    let logits_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("logits-bind"),
        layout: &logits_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: logits_shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: logits_inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: logits_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: logits_scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: logits_outputs_buf.as_entire_binding(),
            },
        ],
    });
    let loss_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loss-bind"),
        layout: &loss_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: loss_shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: loss_inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: loss_scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: loss_outputs_buf.as_entire_binding(),
            },
        ],
    });
    let solve_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("solve-bind"),
        layout: &solve_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: solve_shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: core_inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: core_outputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: memory_outputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: solve_state_buf.as_entire_binding(),
            },
        ],
    });

    let read_seq_src_offset = bytes_len_f32(n3, "read_seq_src_offset")?;
    let proposal_src_offset = bytes_len_f32(n3, "proposal_src_offset")?;
    let proposal_to_context_dst_offset = 0;
    let x_to_context_dst_offset = bytes_len_f32(n3, "x_to_context_dst_offset")?;
    let proposal_to_memory_dst_offset = bytes_len_f32(n3, "proposal_to_memory_dst_offset")?;
    let proposal_to_core_dst_offset = bytes_len_f32(n3, "proposal_to_core_dst_offset")?;
    let x_to_core_dst_offset = bytes_len_f32(2 * n3, "x_to_core_dst_offset")?;
    let u_to_logits_dst_offset = bytes_len_f32(n3, "u_to_logits_dst_offset")?;
    let context_to_memory_dst_offset = bytes_len_f32(2 * n3, "context_to_memory_dst_offset")?;
    let context_to_core_dst_offset = bytes_len_f32(3 * n3, "context_to_core_dst_offset")?;
    let memory_read_dst_offset = bytes_len_f32(4 * n3, "memory_read_dst_offset")?;
    let read_seq_bytes = bytes_len_f32(n3, "read_seq")?;
    let lowest_u_src_offset = bytes_len_f32(n3, "lowest_u_src_offset")?;
    let lowest_memory_src_offset = bytes_len_f32(2 * n3, "lowest_memory_src_offset")?;

    let dispatch_single_step = |encoder: &mut wgpu::CommandEncoder| {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("memory-pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &memory_bind, &[]);
            pass.set_pipeline(&p_mem_source);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            pass.set_pipeline(&p_mem_project);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            pass.set_pipeline(&p_mem_scan);
            pass.dispatch_workgroups(b, d.div_ceil(64), 1);
            pass.set_pipeline(&p_mem_read);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(
            &memory_outputs_buf,
            read_seq_src_offset,
            &core_inputs_buf,
            memory_read_dst_offset,
            read_seq_bytes,
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("core-pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &core_bind, &[]);
            pass.set_pipeline(&p_core_norm);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            pass.set_pipeline(&p_core_local);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            pass.set_pipeline(&p_core_branch);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            pass.set_pipeline(&p_core_h);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            pass.set_pipeline(&p_core_h_mean);
            pass.dispatch_workgroups(b, d.div_ceil(8), 1);
            pass.set_pipeline(&p_core_mlp0);
            pass.dispatch_workgroups((b * t).div_ceil(8), h.div_ceil(8), 1);
            pass.set_pipeline(&p_core_raw);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            pass.set_pipeline(&p_core_u_next);
            pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        }
    };
    let dispatch_proposal = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("proposal-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &proposal_bind, &[]);
        pass.set_pipeline(&p_proposal_embed);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_proposal_local);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_proposal_point_h);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_proposal_mlp0);
        pass.dispatch_workgroups((b * t).div_ceil(8), h.div_ceil(8), 1);
        pass.set_pipeline(&p_proposal_raw);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_proposal_out);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
    };
    let dispatch_context = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("context-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &context_bind, &[]);
        pass.set_pipeline(&p_context_base);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_context_project);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_context_scan);
        pass.dispatch_workgroups(b, d.div_ceil(64), 1);
        pass.set_pipeline(&p_context_read);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
    };
    let dispatch_logits = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("logits-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &logits_bind, &[]);
        pass.set_pipeline(&p_logits_norm);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_logits_head);
        pass.dispatch_workgroups((b * t).div_ceil(8), vocab.div_ceil(8), 1);
    };
    let dispatch_loss = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("loss-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &loss_bind, &[]);
        pass.set_pipeline(&p_loss_token);
        pass.dispatch_workgroups((b * t).div_ceil(256), 1, 1);
        pass.set_pipeline(&p_loss_partial);
        pass.dispatch_workgroups((b * t).div_ceil(256), 1, 1);
        pass.set_pipeline(&p_loss_final);
        pass.dispatch_workgroups(1, 1, 1);
    };
    let dispatch_solve = |encoder: &mut wgpu::CommandEncoder| {
        encoder.copy_buffer_to_buffer(
            &memory_inputs_init_buf,
            0,
            &memory_inputs_buf,
            0,
            memory_inputs_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &core_inputs_init_buf,
            0,
            &core_inputs_buf,
            0,
            core_inputs_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &solve_state_init_buf,
            0,
            &solve_state_buf,
            0,
            solve_state_bytes,
        );
        dispatch_proposal(encoder);
        encoder.copy_buffer_to_buffer(
            &proposal_outputs_buf,
            0,
            &context_inputs_buf,
            x_to_context_dst_offset,
            read_seq_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &proposal_outputs_buf,
            proposal_src_offset,
            &context_inputs_buf,
            proposal_to_context_dst_offset,
            read_seq_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &proposal_outputs_buf,
            proposal_src_offset,
            &memory_inputs_buf,
            proposal_to_memory_dst_offset,
            read_seq_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &proposal_outputs_buf,
            proposal_src_offset,
            &core_inputs_buf,
            proposal_to_core_dst_offset,
            read_seq_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &proposal_outputs_buf,
            0,
            &core_inputs_buf,
            x_to_core_dst_offset,
            read_seq_bytes,
        );
        dispatch_context(encoder);
        encoder.copy_buffer_to_buffer(
            &context_outputs_buf,
            0,
            &memory_inputs_buf,
            context_to_memory_dst_offset,
            read_seq_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &context_outputs_buf,
            0,
            &core_inputs_buf,
            context_to_core_dst_offset,
            read_seq_bytes,
        );
        for _ in 0..f.manifest.meta.deq_iters {
            dispatch_single_step(encoder);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("solve-update-pass"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &solve_bind, &[]);
                pass.set_pipeline(&p_solve_partial);
                pass.dispatch_workgroups(1, b, chunks_per_batch_u32);
                pass.set_pipeline(&p_solve_update);
                pass.dispatch_workgroups(b, 1, 1);
                pass.set_pipeline(&p_solve_copy);
                pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
            }
            encoder.copy_buffer_to_buffer(
                &core_outputs_buf,
                0,
                &memory_inputs_buf,
                0,
                read_seq_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &core_outputs_buf,
                0,
                &core_inputs_buf,
                0,
                read_seq_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &memory_outputs_buf,
                0,
                &solve_state_buf,
                0,
                read_seq_bytes,
            );
        }
        encoder.copy_buffer_to_buffer(
            &proposal_outputs_buf,
            proposal_src_offset,
            &logits_inputs_buf,
            0,
            read_seq_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &solve_state_buf,
            lowest_u_src_offset,
            &logits_inputs_buf,
            u_to_logits_dst_offset,
            read_seq_bytes,
        );
        dispatch_logits(encoder);
        encoder.copy_buffer_to_buffer(
            &logits_outputs_buf,
            0,
            &loss_inputs_buf,
            0,
            logits_outputs_bytes,
        );
        dispatch_loss(encoder);
        if effective_phantom_steps > 0 {
            encoder.copy_buffer_to_buffer(
                &solve_state_buf,
                lowest_u_src_offset,
                &memory_inputs_buf,
                0,
                read_seq_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &solve_state_buf,
                lowest_u_src_offset,
                &core_inputs_buf,
                0,
                read_seq_bytes,
            );
            for step in 0..effective_phantom_steps {
                dispatch_single_step(encoder);
                if step + 1 < effective_phantom_steps {
                    encoder.copy_buffer_to_buffer(
                        &core_outputs_buf,
                        0,
                        &memory_inputs_buf,
                        0,
                        read_seq_bytes,
                    );
                    encoder.copy_buffer_to_buffer(
                        &core_outputs_buf,
                        0,
                        &core_inputs_buf,
                        0,
                        read_seq_bytes,
                    );
                }
            }
            encoder.copy_buffer_to_buffer(
                &proposal_outputs_buf,
                proposal_src_offset,
                &logits_inputs_buf,
                0,
                read_seq_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &core_outputs_buf,
                0,
                &logits_inputs_buf,
                u_to_logits_dst_offset,
                read_seq_bytes,
            );
            dispatch_logits(encoder);
            encoder.copy_buffer_to_buffer(
                &logits_outputs_buf,
                0,
                &loss_inputs_buf,
                0,
                logits_outputs_bytes,
            );
            dispatch_loss(encoder);
        }
    };

    let mut warmup = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("warmup"),
    });
    dispatch_solve(&mut warmup);
    queue.submit(Some(warmup.finish()));
    device.poll(wgpu::Maintain::Wait);

    let repeat = repeat.max(1);
    let start = Instant::now();
    for _ in 0..repeat {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("timed"),
        });
        dispatch_solve(&mut encoder);
        queue.submit(Some(encoder.finish()));
    }
    device.poll(wgpu::Maintain::Wait);
    let elapsed = start.elapsed();
    println!(
        "full_solve_wgpu_throughput repeat={} deq_iters={} total_ms={:.4} avg_ms={:.4} scope=tokens_proposal_context_fixed_point_loop_gpu_wait_no_cpu_copyback",
        repeat,
        f.manifest.meta.deq_iters,
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1000.0 / repeat as f64,
    );

    let u_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lowest-u-staging"),
        size: n3_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let proposal_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("proposal-staging"),
        size: proposal_outputs_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let context_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("context-staging"),
        size: context_outputs_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let z_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("z-staging"),
        size: n3_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let logits_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("logits-staging"),
        size: logits_outputs_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let loss_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loss-staging"),
        size: loss_outputs_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let memory_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lowest-memory-staging"),
        size: n3_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copyback"),
    });
    if effective_phantom_steps > 0 {
        encoder.copy_buffer_to_buffer(&core_outputs_buf, 0, &u_staging, 0, n3_bytes);
        encoder.copy_buffer_to_buffer(&memory_outputs_buf, 0, &memory_staging, 0, n3_bytes);
    } else {
        encoder.copy_buffer_to_buffer(
            &solve_state_buf,
            lowest_u_src_offset,
            &u_staging,
            0,
            n3_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &solve_state_buf,
            lowest_memory_src_offset,
            &memory_staging,
            0,
            n3_bytes,
        );
    }
    encoder.copy_buffer_to_buffer(
        &proposal_outputs_buf,
        0,
        &proposal_staging,
        0,
        proposal_outputs_bytes,
    );
    encoder.copy_buffer_to_buffer(
        &context_outputs_buf,
        0,
        &context_staging,
        0,
        context_outputs_bytes,
    );
    encoder.copy_buffer_to_buffer(&logits_scratch_buf, 0, &z_staging, 0, n3_bytes);
    encoder.copy_buffer_to_buffer(
        &logits_outputs_buf,
        0,
        &logits_staging,
        0,
        logits_outputs_bytes,
    );
    encoder.copy_buffer_to_buffer(&loss_outputs_buf, 0, &loss_staging, 0, loss_outputs_bytes);
    queue.submit(Some(encoder.finish()));

    let core_slice = u_staging.slice(..);
    let memory_slice = memory_staging.slice(..);
    let proposal_slice = proposal_staging.slice(..);
    let context_slice = context_staging.slice(..);
    let z_slice = z_staging.slice(..);
    let logits_slice = logits_staging.slice(..);
    let loss_slice = loss_staging.slice(..);
    let (core_sender, core_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    let (memory_sender, memory_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    let (proposal_sender, proposal_receiver) =
        futures_intrusive::channel::shared::oneshot_channel();
    let (context_sender, context_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    let (z_sender, z_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    let (logits_sender, logits_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    let (loss_sender, loss_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    core_slice.map_async(wgpu::MapMode::Read, move |v| core_sender.send(v).unwrap());
    memory_slice.map_async(wgpu::MapMode::Read, move |v| memory_sender.send(v).unwrap());
    proposal_slice.map_async(wgpu::MapMode::Read, move |v| {
        proposal_sender.send(v).unwrap()
    });
    context_slice.map_async(wgpu::MapMode::Read, move |v| {
        context_sender.send(v).unwrap()
    });
    z_slice.map_async(wgpu::MapMode::Read, move |v| z_sender.send(v).unwrap());
    logits_slice.map_async(wgpu::MapMode::Read, move |v| logits_sender.send(v).unwrap());
    loss_slice.map_async(wgpu::MapMode::Read, move |v| loss_sender.send(v).unwrap());
    device.poll(wgpu::Maintain::Wait);
    core_receiver
        .receive()
        .await
        .context("core map receive")??;
    memory_receiver
        .receive()
        .await
        .context("memory map receive")??;
    proposal_receiver
        .receive()
        .await
        .context("proposal map receive")??;
    context_receiver
        .receive()
        .await
        .context("context map receive")??;
    z_receiver.receive().await.context("z map receive")??;
    logits_receiver
        .receive()
        .await
        .context("logits map receive")??;
    loss_receiver
        .receive()
        .await
        .context("loss map receive")??;
    let core_mapped = core_slice.get_mapped_range();
    let memory_mapped = memory_slice.get_mapped_range();
    let proposal_mapped = proposal_slice.get_mapped_range();
    let context_mapped = context_slice.get_mapped_range();
    let z_mapped = z_slice.get_mapped_range();
    let logits_mapped = logits_slice.get_mapped_range();
    let loss_mapped = loss_slice.get_mapped_range();
    let u_star = bytemuck::cast_slice(&core_mapped).to_vec();
    let memory_seq = bytemuck::cast_slice(&memory_mapped).to_vec();
    let proposal_outputs: Vec<f32> = bytemuck::cast_slice(&proposal_mapped).to_vec();
    let context = bytemuck::cast_slice(&context_mapped).to_vec();
    let z_star = bytemuck::cast_slice(&z_mapped).to_vec();
    let logits = bytemuck::cast_slice(&logits_mapped).to_vec();
    let loss_outputs: Vec<f32> = bytemuck::cast_slice(&loss_mapped).to_vec();
    drop(core_mapped);
    drop(memory_mapped);
    drop(proposal_mapped);
    drop(context_mapped);
    drop(z_mapped);
    drop(logits_mapped);
    drop(loss_mapped);
    u_staging.unmap();
    memory_staging.unmap();
    proposal_staging.unmap();
    context_staging.unmap();
    z_staging.unmap();
    logits_staging.unmap();
    loss_staging.unmap();
    let x = proposal_outputs[..n3].to_vec();
    let proposal = proposal_outputs[n3..].to_vec();
    let token_count = (b * t) as usize;
    let loss_per_token = loss_outputs[..token_count].to_vec();
    let loss = vec![loss_outputs[token_count]];
    Ok((
        x,
        proposal,
        context,
        z_star,
        logits,
        loss_per_token,
        loss,
        u_star,
        memory_seq,
    ))
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let fixture_dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "../fixtures/fpm_deq_solve".into()),
    );
    let mut repeat = 3usize;
    let mut backward_mode = BackwardMode::Eval;
    let mut phantom_steps = 1usize;
    while let Some(arg) = args.next() {
        if arg == "--repeat" {
            repeat = args
                .next()
                .context("--repeat requires value")?
                .parse()
                .context("invalid repeat")?;
        } else if arg == "--backward-mode" {
            backward_mode =
                BackwardMode::parse(&args.next().context("--backward-mode requires value")?)?;
        } else if arg == "--phantom-steps" {
            phantom_steps = args
                .next()
                .context("--phantom-steps requires value")?
                .parse()
                .context("invalid phantom steps")?;
            if phantom_steps < 1 {
                bail!("--phantom-steps must be >= 1");
            }
        } else {
            bail!("unknown argument {arg}");
        }
    }
    if backward_mode == BackwardMode::Phantom1 {
        phantom_steps = 1;
    }
    let f = load_fixture(&fixture_dir)?;
    if backward_mode != BackwardMode::Eval {
        let fixture_phantom_steps = f.manifest.meta.phantom_steps.unwrap_or(1);
        if fixture_phantom_steps != phantom_steps {
            bail!(
                "fixture phantom_steps={} does not match requested phantom_steps={}",
                fixture_phantom_steps,
                phantom_steps
            );
        }
    }
    println!(
        "full_solve_runner fixture={} seed={} batch={} seq_len={} d_model={} deq_iters={} repeat={} backward_mode={:?} phantom_steps={}",
        fixture_dir.display(),
        f.manifest.meta.seed,
        f.manifest.meta.batch_size,
        f.manifest.meta.seq_len,
        f.manifest.meta.d_model,
        f.manifest.meta.deq_iters,
        repeat,
        backward_mode,
        phantom_steps
    );
    let (x, proposal, context, z_star, logits, loss_per_token, loss, u_star, memory_seq) =
        pollster::block_on(run_wgpu(&f, repeat, backward_mode, phantom_steps))?;
    let ok_x = compare("wgpu_x", &x, &f.tensors["x"], 1e-4, 1e-3);
    let ok_p = compare(
        "wgpu_proposal",
        &proposal,
        &f.tensors["proposal"],
        1e-4,
        1e-3,
    );
    let ok_c = compare("wgpu_context", &context, &f.tensors["context"], 1e-4, 1e-3);
    let train_mode = backward_mode != BackwardMode::Eval;
    let (z_ref, logits_ref, loss_pt_ref, loss_ref, u_ref, memory_ref) = if train_mode {
        (
            "train_z_star",
            "train_logits",
            "train_loss_per_token",
            "train_loss",
            "train_u_star",
            "train_memory_seq_star",
        )
    } else {
        (
            "z_star",
            "logits",
            "loss_per_token",
            "loss",
            "u_star",
            "memory_seq_star",
        )
    };
    for key in [z_ref, logits_ref, loss_pt_ref, loss_ref, u_ref, memory_ref] {
        if !f.tensors.contains_key(key) {
            bail!(
                "fixture missing reference {key} for backward_mode={:?}",
                backward_mode
            );
        }
    }
    let ok_z = compare("wgpu_z_star", &z_star, &f.tensors[z_ref], 1e-4, 1e-3);
    let ok_l = compare("wgpu_logits", &logits, &f.tensors[logits_ref], 1e-4, 1e-3);
    let ok_loss_pt = compare(
        "wgpu_loss_per_token",
        &loss_per_token,
        &f.tensors[loss_pt_ref],
        1e-4,
        1e-3,
    );
    let ok_loss = compare("wgpu_loss", &loss, &f.tensors[loss_ref], 1e-4, 1e-3);
    let ok_u = compare("wgpu_u_star", &u_star, &f.tensors[u_ref], 1e-4, 1e-3);
    let ok_m = compare(
        "wgpu_memory_seq_star",
        &memory_seq,
        &f.tensors[memory_ref],
        1e-4,
        1e-3,
    );
    if !(ok_x && ok_p && ok_c && ok_z && ok_l && ok_loss_pt && ok_loss && ok_u && ok_m) {
        bail!("full solve validation failed");
    }
    Ok(())
}
