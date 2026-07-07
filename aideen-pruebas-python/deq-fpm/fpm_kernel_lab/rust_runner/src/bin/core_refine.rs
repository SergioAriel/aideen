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
struct ShapeUniform {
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
    seed: u64,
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

fn pack_inputs(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    for key in ["u", "proposal", "x", "context", "memory_read"] {
        v.extend(&f.tensors[key]);
    }
    v
}
fn pack_weights(f: &Fixture) -> Vec<f32> {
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

fn load_fixture(dir: &Path) -> Result<Fixture> {
    let manifest: Manifest = serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)?;
    let b = manifest.meta.batch_size;
    let t = manifest.meta.seq_len;
    let d = manifest.meta.d_model;
    let hidden = manifest.meta.mlp_mult * d;
    for key in ["u", "proposal", "x", "context", "memory_read"] {
        expect_shape(get(&manifest.inputs, key)?, key, &[b, t, d])?;
    }
    for key in ["norm_u_weight", "norm_p_weight", "norm_x_weight"] {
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
    for key in ["lambda_logit", "scale_logit"] {
        expect_shape(get(&manifest.weights, key)?, key, &[1])?;
    }
    expect_shape(get(&manifest.reference, "u_next")?, "u_next", &[b, t, d])?;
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

async fn run_wgpu(f: &Fixture, repeat: usize) -> Result<Vec<f32>> {
    let b = u32::try_from(f.manifest.meta.batch_size).context("batch u32")?;
    let t = u32::try_from(f.manifest.meta.seq_len).context("seq u32")?;
    let d = u32::try_from(f.manifest.meta.d_model).context("d u32")?;
    let h = u32::try_from(f.manifest.meta.mlp_mult * f.manifest.meta.d_model).context("h u32")?;
    let k = u32::try_from(f.manifest.meta.refine_kernel_size).context("kernel u32")?;
    let n3 = (b * t * d) as usize;
    let nh3 = (b * t * h) as usize;
    let nbd = (b * d) as usize;
    let inputs = pack_inputs(f);
    let weights = pack_weights(f);
    let scratch_len = checked_product(&[8, n3], "8*n3")?
        .checked_add(nbd)
        .context("scratch + nbd")?
        .checked_add(nh3)
        .context("scratch + nh3")?
        .checked_add(n3)
        .context("scratch + raw")?;
    let scratch = vec![0.0f32; scratch_len];
    let outputs = vec![0.0f32; n3];
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .context("request adapter")?;
    let max_wg = adapter.limits().max_compute_workgroups_per_dimension;
    for (name, value) in [
        ("bt workgroups", (b * t).div_ceil(8)),
        ("d workgroups", d.div_ceil(8)),
        ("h workgroups", h.div_ceil(8)),
    ] {
        if value > max_wg {
            bail!("{name}={value} exceeds max_compute_workgroups_per_dimension={max_wg}");
        }
    }
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("core-refine-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        )
        .await?;
    let shape = ShapeUniform {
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
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shape"),
        contents: bytemuck::bytes_of(&shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("inputs"),
        contents: bytemuck::cast_slice(&inputs),
        usage,
    });
    let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("weights"),
        contents: bytemuck::cast_slice(&weights),
        usage,
    });
    let scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scratch"),
        contents: bytemuck::cast_slice(&scratch),
        usage,
    });
    let outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("outputs"),
        contents: bytemuck::cast_slice(&outputs),
        usage,
    });
    let shape_bytes = std::mem::size_of::<ShapeUniform>() as u64;
    let inputs_bytes = bytes_len_f32(inputs.len(), "inputs")?;
    let weights_bytes = bytes_len_f32(weights.len(), "weights")?;
    let scratch_bytes = bytes_len_f32(scratch.len(), "scratch")?;
    let outputs_bytes = bytes_len_f32(outputs.len(), "outputs")?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-core-refine"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../../../kernels/fpm_core_refine.wgsl").into(),
        ),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("layout"),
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
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let make_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: entry,
        })
    };
    let p_norm = make_pipeline("core_norm_main");
    let p_local = make_pipeline("core_u_local_main");
    let p_branch = make_pipeline("core_branch_main");
    let p_h = make_pipeline("core_h_main");
    let p_h_mean = make_pipeline("core_h_mean_main");
    let p_mlp0 = make_pipeline("core_mlp0_main");
    let p_raw = make_pipeline("core_raw_main");
    let p_u_next = make_pipeline("core_u_next_main");
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bind"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: shape_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: inputs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: outputs_buf.as_entire_binding(),
            },
        ],
    });
    let dispatch_once = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("core-refine-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&p_norm);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_local);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_branch);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_h);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_h_mean);
        pass.dispatch_workgroups(b, d.div_ceil(8), 1);
        pass.set_pipeline(&p_mlp0);
        pass.dispatch_workgroups((b * t).div_ceil(8), h.div_ceil(8), 1);
        pass.set_pipeline(&p_raw);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_u_next);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
    };
    let mut warmup = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("warmup"),
    });
    dispatch_once(&mut warmup);
    queue.submit(Some(warmup.finish()));
    device.poll(wgpu::Maintain::Wait);
    let repeat = repeat.max(1);
    let start = Instant::now();
    for _ in 0..repeat {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("timed"),
        });
        dispatch_once(&mut encoder);
        queue.submit(Some(encoder.finish()));
    }
    device.poll(wgpu::Maintain::Wait);
    let elapsed = start.elapsed();
    println!("core_refine_wgpu_throughput repeat={} total_ms={:.4} avg_ms={:.4} scope=encode_submit_gpu_wait_no_copyback", repeat, elapsed.as_secs_f64()*1000.0, elapsed.as_secs_f64()*1000.0/repeat as f64);
    let out_bytes = bytes_len_f32(outputs.len(), "outputs")?;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copy"),
    });
    encoder.copy_buffer_to_buffer(&outputs_buf, 0, &staging, 0, out_bytes);
    queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
    slice.map_async(wgpu::MapMode::Read, move |v| sender.send(v).unwrap());
    device.poll(wgpu::Maintain::Wait);
    receiver.receive().await.context("map receive")??;
    let mapped = slice.get_mapped_range();
    let out = bytemuck::cast_slice(&mapped).to_vec();
    Ok(out)
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let fixture_dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "../fixtures/fpm_core_iteration".into()),
    );
    let mut repeat = 3usize;
    while let Some(arg) = args.next() {
        if arg == "--repeat" {
            repeat = args
                .next()
                .context("--repeat requires value")?
                .parse()
                .context("invalid repeat")?;
        } else {
            bail!("unknown argument {arg}");
        }
    }
    let f = load_fixture(&fixture_dir)?;
    println!(
        "core_refine_runner fixture={} seed={} batch={} seq_len={} d_model={} repeat={}",
        fixture_dir.display(),
        f.manifest.meta.seed,
        f.manifest.meta.batch_size,
        f.manifest.meta.seq_len,
        f.manifest.meta.d_model,
        repeat
    );
    let out = pollster::block_on(run_wgpu(&f, repeat))?;
    let ok = compare("wgpu_u_next", &out, &f.tensors["u_next"], 1e-4, 1e-3);
    if !ok {
        bail!("core refine validation failed");
    }
    Ok(())
}
