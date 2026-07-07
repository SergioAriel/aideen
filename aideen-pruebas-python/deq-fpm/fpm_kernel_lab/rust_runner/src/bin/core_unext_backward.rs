use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShapeUniform {
    batch_size: u32,
    seq_len: u32,
    d_model: u32,
    _pad0: u32,
    deq_beta: f32,
    refine_scale_range: f32,
    _pad1: f32,
    _pad2: f32,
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
    deq_beta: f32,
    refine_scale_range: f32,
    seed: u64,
    #[allow(dead_code)]
    target: String,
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

fn load_fixture(dir: &Path) -> Result<Fixture> {
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).context("read manifest")?)
            .context("parse manifest")?;
    let b = manifest.meta.batch_size;
    let t = manifest.meta.seq_len;
    let d = manifest.meta.d_model;
    for key in ["u", "raw", "memory_read", "grad_u_next"] {
        expect_shape(get(&manifest.inputs, key)?, key, &[b, t, d])?;
    }
    expect_shape(get(&manifest.inputs, "h_mean")?, "h_mean", &[b, d])?;
    for key in ["lambda_logit", "scale_logit"] {
        expect_shape(get(&manifest.weights, key)?, key, &[1])?;
    }
    expect_shape(
        get(&manifest.weights, "dynamic_channel_scale_weight")?,
        "dynamic_channel_scale_weight",
        &[d, d],
    )?;
    expect_shape(
        get(&manifest.weights, "dynamic_channel_scale_bias")?,
        "dynamic_channel_scale_bias",
        &[d],
    )?;
    for key in ["u_next", "grad_u", "grad_raw", "grad_memory_read"] {
        expect_shape(get(&manifest.reference, key)?, key, &[b, t, d])?;
    }
    expect_shape(
        get(&manifest.reference, "grad_h_mean")?,
        "grad_h_mean",
        &[b, d],
    )?;
    for key in ["grad_lambda_logit", "grad_scale_logit"] {
        expect_shape(get(&manifest.reference, key)?, key, &[1])?;
    }
    expect_shape(
        get(&manifest.reference, "grad_dynamic_channel_scale_weight")?,
        "grad_dynamic_channel_scale_weight",
        &[d, d],
    )?;
    expect_shape(
        get(&manifest.reference, "grad_dynamic_channel_scale_bias")?,
        "grad_dynamic_channel_scale_bias",
        &[d],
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

fn pack_inputs(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    for key in ["u", "raw", "h_mean", "memory_read", "grad_u_next"] {
        v.extend(&f.tensors[key]);
    }
    v
}

fn pack_weights(f: &Fixture) -> Vec<f32> {
    let mut v = Vec::new();
    for key in [
        "lambda_logit",
        "scale_logit",
        "dynamic_channel_scale_weight",
        "dynamic_channel_scale_bias",
    ] {
        v.extend(&f.tensors[key]);
    }
    v
}

async fn run_wgpu(
    f: &Fixture,
    repeat: usize,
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
    let b = u32::try_from(f.manifest.meta.batch_size)?;
    let t = u32::try_from(f.manifest.meta.seq_len)?;
    let d = u32::try_from(f.manifest.meta.d_model)?;
    let n3 = (b * t * d) as usize;
    let nbd = (b * d) as usize;
    let nd2 = (d * d) as usize;
    let outputs_len = (4 * n3) + nbd + 2 + nd2 + d as usize;
    let scratch_len = nbd;
    let inputs = pack_inputs(f);
    let weights = pack_weights(f);
    let outputs = vec![0.0f32; outputs_len];
    let scratch = vec![0.0f32; scratch_len];

    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .context("request adapter")?;
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("core-unext-bwd-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        )
        .await
        .context("request device")?;

    let shape = ShapeUniform {
        batch_size: b,
        seq_len: t,
        d_model: d,
        _pad0: 0,
        deq_beta: f.manifest.meta.deq_beta,
        refine_scale_range: f.manifest.meta.refine_scale_range,
        _pad1: 0.0,
        _pad2: 0.0,
    };
    let shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-unext-bwd-shape"),
        contents: bytemuck::bytes_of(&shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let inputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-unext-bwd-inputs"),
        contents: bytemuck::cast_slice(&inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-unext-bwd-weights"),
        contents: bytemuck::cast_slice(&weights),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let scratch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-unext-bwd-scratch"),
        contents: bytemuck::cast_slice(&scratch),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let outputs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("core-unext-bwd-outputs"),
        contents: bytemuck::cast_slice(&outputs),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-core-unext-backward"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../../../kernels/fpm_core_unext_backward.wgsl").into(),
        ),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("core-unext-bwd-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("core-unext-bwd-bind"),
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
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("core-unext-bwd-pipeline-layout"),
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
    let p_main = make_pipeline("unext_bwd_main");
    let p_channel = make_pipeline("unext_bwd_channel_main");
    let p_scalars = make_pipeline("unext_bwd_scalars_main");
    let p_h_mean = make_pipeline("unext_bwd_h_mean_main");
    let p_dyn_weight = make_pipeline("unext_bwd_dyn_weight_main");
    let p_dyn_bias = make_pipeline("unext_bwd_dyn_bias_main");
    let dispatch_once = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("core-unext-bwd-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&p_main);
        pass.dispatch_workgroups((b * t).div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_channel);
        pass.dispatch_workgroups(b.div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_scalars);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&p_h_mean);
        pass.dispatch_workgroups(b.div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_dyn_weight);
        pass.dispatch_workgroups(d.div_ceil(8), d.div_ceil(8), 1);
        pass.set_pipeline(&p_dyn_bias);
        pass.dispatch_workgroups(d.div_ceil(256), 1, 1);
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
    println!(
        "core_unext_backward_wgpu_throughput repeat={} total_ms={:.4} avg_ms={:.4} scope=core_unext_backward_gpu_wait_no_copyback",
        repeat,
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1000.0 / repeat as f64
    );

    let outputs_bytes = (outputs_len * std::mem::size_of::<f32>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("core-unext-bwd-staging"),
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
    let mut pos = 0usize;
    let u_next = out[pos..pos + n3].to_vec();
    pos += n3;
    let grad_u = out[pos..pos + n3].to_vec();
    pos += n3;
    let grad_raw = out[pos..pos + n3].to_vec();
    pos += n3;
    let grad_h_mean = out[pos..pos + nbd].to_vec();
    pos += nbd;
    let grad_memory_read = out[pos..pos + n3].to_vec();
    pos += n3;
    let grad_lambda = out[pos..pos + 1].to_vec();
    pos += 1;
    let grad_scale = out[pos..pos + 1].to_vec();
    pos += 1;
    let grad_dyn_weight = out[pos..pos + nd2].to_vec();
    pos += nd2;
    let grad_dyn_bias = out[pos..pos + d as usize].to_vec();
    Ok((
        u_next,
        grad_u,
        grad_raw,
        grad_h_mean,
        grad_memory_read,
        grad_lambda,
        grad_scale,
        grad_dyn_weight,
        grad_dyn_bias,
    ))
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let fixture_dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "../fixtures/fpm_core_unext_backward".into()),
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
        "core_unext_backward_runner fixture={} seed={} batch={} seq_len={} d_model={} repeat={}",
        fixture_dir.display(),
        f.manifest.meta.seed,
        f.manifest.meta.batch_size,
        f.manifest.meta.seq_len,
        f.manifest.meta.d_model,
        repeat
    );
    let (
        u_next,
        grad_u,
        grad_raw,
        grad_h_mean,
        grad_memory_read,
        grad_lambda,
        grad_scale,
        grad_dyn_weight,
        grad_dyn_bias,
    ) = pollster::block_on(run_wgpu(&f, repeat))?;
    let ok_u_next = compare("wgpu_u_next", &u_next, &f.tensors["u_next"], 1e-4, 1e-3);
    let ok_u = compare("wgpu_grad_u", &grad_u, &f.tensors["grad_u"], 1e-4, 1e-3);
    let ok_raw = compare(
        "wgpu_grad_raw",
        &grad_raw,
        &f.tensors["grad_raw"],
        1e-4,
        1e-3,
    );
    let ok_h = compare(
        "wgpu_grad_h_mean",
        &grad_h_mean,
        &f.tensors["grad_h_mean"],
        1e-4,
        1e-3,
    );
    let ok_mem = compare(
        "wgpu_grad_memory_read",
        &grad_memory_read,
        &f.tensors["grad_memory_read"],
        1e-4,
        1e-3,
    );
    let ok_lam = compare(
        "wgpu_grad_lambda_logit",
        &grad_lambda,
        &f.tensors["grad_lambda_logit"],
        1e-4,
        1e-3,
    );
    let ok_scale = compare(
        "wgpu_grad_scale_logit",
        &grad_scale,
        &f.tensors["grad_scale_logit"],
        1e-4,
        1e-3,
    );
    let ok_w = compare(
        "wgpu_grad_dynamic_channel_scale_weight",
        &grad_dyn_weight,
        &f.tensors["grad_dynamic_channel_scale_weight"],
        1e-4,
        1e-3,
    );
    let ok_b = compare(
        "wgpu_grad_dynamic_channel_scale_bias",
        &grad_dyn_bias,
        &f.tensors["grad_dynamic_channel_scale_bias"],
        1e-4,
        1e-3,
    );
    if !(ok_u_next && ok_u && ok_raw && ok_h && ok_mem && ok_lam && ok_scale && ok_w && ok_b) {
        bail!("core u_next backward validation failed");
    }
    Ok(())
}
