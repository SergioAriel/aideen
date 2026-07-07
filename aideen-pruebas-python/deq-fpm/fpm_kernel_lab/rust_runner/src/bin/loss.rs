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
    vocab_size: usize,
    seed: u64,
}
#[derive(Debug, Deserialize)]
struct Manifest {
    meta: Meta,
    inputs: HashMap<String, TensorEntry>,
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
    let v = manifest.meta.vocab_size;
    expect_shape(get(&manifest.inputs, "logits")?, "logits", &[b, t, v])?;
    expect_shape(get(&manifest.inputs, "targets")?, "targets", &[b, t])?;
    expect_shape(
        get(&manifest.reference, "loss_per_token")?,
        "loss_per_token",
        &[b, t],
    )?;
    expect_shape(get(&manifest.reference, "loss")?, "loss", &[1])?;
    expect_shape(
        get(&manifest.reference, "grad_logits")?,
        "grad_logits",
        &[b, t, v],
    )?;
    let mut tensors = HashMap::new();
    for (key, entry) in manifest.inputs.iter().chain(manifest.reference.iter()) {
        tensors.insert(key.clone(), load_f32(dir, entry)?);
    }
    Ok(Fixture { manifest, tensors })
}
fn pack_inputs(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    v.extend(&f.tensors["logits"]);
    v.extend(&f.tensors["targets"]);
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

async fn run_wgpu(f: &Fixture, repeat: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let b = u32::try_from(f.manifest.meta.batch_size)?;
    let t = u32::try_from(f.manifest.meta.seq_len)?;
    let vocab = u32::try_from(f.manifest.meta.vocab_size)?;
    let token_count = b * t;
    let chunks = (token_count as usize).div_ceil(256);
    let inputs = pack_inputs(f);
    let scratch = vec![0.0f32; token_count as usize + chunks];
    let grad_logits_len = (token_count * vocab) as usize;
    let outputs = vec![0.0f32; token_count as usize + 1 + grad_logits_len];
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .context("request adapter")?;
    if token_count.div_ceil(256) > adapter.limits().max_compute_workgroups_per_dimension {
        bail!("token workgroups exceed device limit");
    }
    let storage_limit = adapter.limits().max_storage_buffer_binding_size as u64;
    for (name, len) in [
        ("inputs", inputs.len()),
        ("scratch", scratch.len()),
        ("outputs", outputs.len()),
    ] {
        let bytes = bytes_len_f32(len, name)?;
        if bytes > storage_limit {
            bail!("{name} buffer {bytes} exceeds storage limit {storage_limit}");
        }
    }
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("loss-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        )
        .await?;
    let shape = ShapeUniform {
        batch_size: b,
        seq_len: t,
        vocab_size: vocab,
        token_count,
    };
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-shape"),
        contents: bytemuck::bytes_of(&shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-inputs"),
        contents: bytemuck::cast_slice(&inputs),
        usage,
    });
    let scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-scratch"),
        contents: bytemuck::cast_slice(&scratch),
        usage,
    });
    let outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("loss-outputs"),
        contents: bytemuck::cast_slice(&outputs),
        usage,
    });
    let shape_bytes = std::mem::size_of::<ShapeUniform>() as u64;
    let inputs_bytes = bytes_len_f32(inputs.len(), "inputs")?;
    let scratch_bytes = bytes_len_f32(scratch.len(), "scratch")?;
    let outputs_bytes = bytes_len_f32(outputs.len(), "outputs")?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-loss"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../../kernels/fpm_loss.wgsl").into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("loss-layout"),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(scratch_bytes, "scratch")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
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
        label: Some("loss-pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let p_token = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("loss_per_token_main"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "loss_per_token_main",
    });
    let p_partial = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("loss_reduce_partial_main"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "loss_reduce_partial_main",
    });
    let p_final = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("loss_reduce_final_main"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "loss_reduce_final_main",
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loss-bind"),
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
                resource: scratch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: outputs_buf.as_entire_binding(),
            },
        ],
    });
    let dispatch_once = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("loss-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&p_token);
        pass.dispatch_workgroups(token_count.div_ceil(256), 1, 1);
        pass.set_pipeline(&p_partial);
        pass.dispatch_workgroups(token_count.div_ceil(256), 1, 1);
        pass.set_pipeline(&p_final);
        pass.dispatch_workgroups(1, 1, 1);
    };
    let mut warm = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("warmup"),
    });
    dispatch_once(&mut warm);
    queue.submit(Some(warm.finish()));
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
    println!("loss_wgpu_throughput repeat={} total_ms={:.4} avg_ms={:.4} scope=loss_gpu_wait_no_copyback", repeat, elapsed.as_secs_f64()*1000.0, elapsed.as_secs_f64()*1000.0/repeat as f64);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loss-staging"),
        size: outputs_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copy"),
    });
    enc.copy_buffer_to_buffer(&outputs_buf, 0, &staging, 0, outputs_bytes);
    queue.submit(Some(enc.finish()));
    let slice = staging.slice(..);
    let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
    slice.map_async(wgpu::MapMode::Read, move |v| sender.send(v).unwrap());
    device.poll(wgpu::Maintain::Wait);
    receiver.receive().await.context("map receive")??;
    let mapped = slice.get_mapped_range();
    let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
    let loss_offset = token_count as usize;
    let grad_offset = loss_offset + 1;
    Ok((
        out[..loss_offset].to_vec(),
        vec![out[loss_offset]],
        out[grad_offset..grad_offset + grad_logits_len].to_vec(),
    ))
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let fixture_dir = PathBuf::from(args.next().unwrap_or_else(|| "../fixtures/fpm_loss".into()));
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
        "loss_runner fixture={} seed={} batch={} seq_len={} vocab={} repeat={}",
        fixture_dir.display(),
        f.manifest.meta.seed,
        f.manifest.meta.batch_size,
        f.manifest.meta.seq_len,
        f.manifest.meta.vocab_size,
        repeat
    );
    let (per_token, loss, grad_logits) = pollster::block_on(run_wgpu(&f, repeat))?;
    let ok_pt = compare(
        "wgpu_loss_per_token",
        &per_token,
        &f.tensors["loss_per_token"],
        1e-4,
        1e-3,
    );
    let ok_l = compare("wgpu_loss", &loss, &f.tensors["loss"], 1e-4, 1e-3);
    let ok_g = compare(
        "wgpu_grad_logits",
        &grad_logits,
        &f.tensors["grad_logits"],
        1e-5,
        1e-4,
    );
    if !(ok_pt && ok_l && ok_g) {
        bail!("loss validation failed");
    }
    Ok(())
}
