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
    vocab_size: u32,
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

fn load_fixture(dir: &Path) -> Result<Fixture> {
    let manifest: Manifest = serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)?;
    let b = manifest.meta.batch_size;
    let t = manifest.meta.seq_len;
    let d = manifest.meta.d_model;
    let v = manifest.meta.vocab_size;
    for key in ["proposal", "u_star"] {
        expect_shape(get(&manifest.inputs, key)?, key, &[b, t, d])?;
    }
    expect_shape(
        get(&manifest.weights, "final_norm_weight")?,
        "final_norm_weight",
        &[d],
    )?;
    expect_shape(
        get(&manifest.weights, "embedding_weight")?,
        "embedding_weight",
        &[v, d],
    )?;
    expect_shape(get(&manifest.reference, "z_star")?, "z_star", &[b, t, d])?;
    expect_shape(get(&manifest.reference, "logits")?, "logits", &[b, t, v])?;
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

fn pack_inputs(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    v.extend(&f.tensors["proposal"]);
    v.extend(&f.tensors["u_star"]);
    v
}
fn pack_weights(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    v.extend(&f.tensors["final_norm_weight"]);
    v.extend(&f.tensors["embedding_weight"]);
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

async fn run_wgpu(f: &Fixture, repeat: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = u32::try_from(f.manifest.meta.batch_size)?;
    let t = u32::try_from(f.manifest.meta.seq_len)?;
    let d = u32::try_from(f.manifest.meta.d_model)?;
    let v = u32::try_from(f.manifest.meta.vocab_size)?;
    let n3 = (b * t * d) as usize;
    let logits_len = (b * t * v) as usize;
    let inputs = pack_inputs(f);
    let weights = pack_weights(f);
    let scratch = vec![0.0f32; 2 * n3];
    let outputs = vec![0.0f32; logits_len];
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
        ("bt", (b * t).div_ceil(8)),
        ("d8", d.div_ceil(8)),
        ("v8", v.div_ceil(8)),
    ] {
        if value > max_wg {
            bail!("{name} workgroups={value} exceeds max={max_wg}");
        }
    }
    let storage_limit = adapter.limits().max_storage_buffer_binding_size as u64;
    for (name, len) in [
        ("inputs", 2 * n3),
        ("weights", d as usize + v as usize * d as usize),
        ("scratch", 2 * n3),
        ("outputs", logits_len),
    ] {
        let bytes = bytes_len_f32(len, name)?;
        if bytes > storage_limit {
            bail!("{name} buffer {bytes} exceeds storage limit {storage_limit}");
        }
    }
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("logits-device"),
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
        vocab_size: v,
    };
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-shape"),
        contents: bytemuck::bytes_of(&shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-inputs"),
        contents: bytemuck::cast_slice(&inputs),
        usage,
    });
    let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-weights"),
        contents: bytemuck::cast_slice(&weights),
        usage,
    });
    let scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-scratch"),
        contents: bytemuck::cast_slice(&scratch),
        usage,
    });
    let outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("logits-outputs"),
        contents: bytemuck::cast_slice(&outputs),
        usage,
    });
    let shape_bytes = std::mem::size_of::<ShapeUniform>() as u64;
    let inputs_bytes = bytes_len_f32(inputs.len(), "inputs")?;
    let weights_bytes = bytes_len_f32(weights.len(), "weights")?;
    let scratch_bytes = bytes_len_f32(scratch.len(), "scratch")?;
    let outputs_bytes = bytes_len_f32(outputs.len(), "outputs")?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-logits"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../../kernels/fpm_logits.wgsl").into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("logits-layout"),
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
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("logits-pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let p_norm = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("logits_norm_main"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "logits_norm_main",
    });
    let p_head = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("logits_head_main"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "logits_head_main",
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("logits-bind"),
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
            label: Some("logits-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&p_norm);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_head);
        pass.dispatch_workgroups((b * t).div_ceil(8), v.div_ceil(8), 1);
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
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("timed"),
        });
        dispatch_once(&mut enc);
        queue.submit(Some(enc.finish()));
    }
    device.poll(wgpu::Maintain::Wait);
    let elapsed = start.elapsed();
    println!("logits_wgpu_throughput repeat={} total_ms={:.4} avg_ms={:.4} scope=logits_gpu_wait_no_copyback", repeat, elapsed.as_secs_f64() * 1000.0, elapsed.as_secs_f64() * 1000.0 / repeat as f64);
    let z_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("z-staging"),
        size: bytes_len_f32(n3, "z")?,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let logits_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("logits-staging"),
        size: outputs_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copy"),
    });
    enc.copy_buffer_to_buffer(&scratch_buf, 0, &z_staging, 0, bytes_len_f32(n3, "z")?);
    enc.copy_buffer_to_buffer(&outputs_buf, 0, &logits_staging, 0, outputs_bytes);
    queue.submit(Some(enc.finish()));
    let z_slice = z_staging.slice(..);
    let logits_slice = logits_staging.slice(..);
    let (z_sender, z_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    let (logits_sender, logits_receiver) = futures_intrusive::channel::shared::oneshot_channel();
    z_slice.map_async(wgpu::MapMode::Read, move |v| z_sender.send(v).unwrap());
    logits_slice.map_async(wgpu::MapMode::Read, move |v| logits_sender.send(v).unwrap());
    device.poll(wgpu::Maintain::Wait);
    z_receiver.receive().await.context("z map receive")??;
    logits_receiver
        .receive()
        .await
        .context("logits map receive")??;
    let z_mapped = z_slice.get_mapped_range();
    let logits_mapped = logits_slice.get_mapped_range();
    let z = bytemuck::cast_slice(&z_mapped).to_vec();
    let logits = bytemuck::cast_slice(&logits_mapped).to_vec();
    Ok((z, logits))
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let fixture_dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "../fixtures/fpm_logits".into()),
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
        "logits_runner fixture={} seed={} batch={} seq_len={} d_model={} vocab={} repeat={}",
        fixture_dir.display(),
        f.manifest.meta.seed,
        f.manifest.meta.batch_size,
        f.manifest.meta.seq_len,
        f.manifest.meta.d_model,
        f.manifest.meta.vocab_size,
        repeat
    );
    let (z, logits) = pollster::block_on(run_wgpu(&f, repeat))?;
    let ok_z = compare("wgpu_z_star", &z, &f.tensors["z_star"], 1e-4, 1e-3);
    let ok_l = compare("wgpu_logits", &logits, &f.tensors["logits"], 1e-4, 1e-3);
    if !(ok_z && ok_l) {
        bail!("logits validation failed");
    }
    Ok(())
}
