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
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[derive(Debug, Deserialize)]
struct TensorEntry {
    file: String,
    shape: Vec<usize>,
    dtype: String,
}
#[derive(Debug, Deserialize)]
struct Manifest {
    meta: HashMap<String, serde_json::Value>,
    inputs: HashMap<String, TensorEntry>,
    reference: HashMap<String, TensorEntry>,
}

fn get<'a>(map: &'a HashMap<String, TensorEntry>, key: &str) -> Result<&'a TensorEntry> {
    map.get(key).with_context(|| format!("missing {key}"))
}
fn elem_count(shape: &[usize]) -> usize {
    shape.iter().product()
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
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .with_context(|| format!("{name} byte size overflows usize"))?;
    u64::try_from(bytes).with_context(|| format!("{name} byte size overflows u64"))
}
fn binding_size(bytes: u64, name: &str) -> Result<NonZeroU64> {
    NonZeroU64::new(bytes).with_context(|| format!("{name} binding size is zero"))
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
    let rms = (sum / got.len().max(1) as f32).sqrt();
    println!(
        "{name}_ok={} {name}_max_abs={:.8e} {name}_rms={:.8e} {name}_max_index={}",
        ok as u8, max, rms, max_i
    );
    ok
}

async fn run_wgpu(x: &[f32], repeat: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let n = u32::try_from(x.len()).context("n does not fit u32")?;
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .context("request adapter")?;
    let storage_limit = adapter.limits().max_storage_buffer_binding_size as u64;
    let x_bytes = bytes_len_f32(x.len(), "x")?;
    if x_bytes > storage_limit {
        bail!("x buffer {x_bytes} bytes exceeds max_storage_buffer_binding_size={storage_limit}");
    }
    let workgroups = n.div_ceil(256);
    if workgroups > adapter.limits().max_compute_workgroups_per_dimension {
        bail!("workgroups={workgroups} exceeds max_compute_workgroups_per_dimension");
    }
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("erf-gelu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        )
        .await?;

    let shape = ShapeUniform {
        n,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let zeros = vec![0.0f32; x.len()];
    let shape_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shape"),
        contents: bytemuck::bytes_of(&shape),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("input_x"),
        contents: bytemuck::cast_slice(x),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let erf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("output_erf"),
        contents: bytemuck::cast_slice(&zeros),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let gelu_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("output_gelu"),
        contents: bytemuck::cast_slice(&zeros),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("erf-gelu"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../../kernels/erf_gelu.wgsl").into()),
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
                    min_binding_size: Some(binding_size(
                        std::mem::size_of::<ShapeUniform>() as u64,
                        "shape",
                    )?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(x_bytes, "input_x")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(x_bytes, "output_erf")?),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(binding_size(x_bytes, "output_gelu")?),
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("erf_gelu_main"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: "erf_gelu_main",
    });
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
                resource: input_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: erf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: gelu_buf.as_entire_binding(),
            },
        ],
    });
    let dispatch_once = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("erf-gelu-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&pipeline);
        pass.dispatch_workgroups(workgroups, 1, 1);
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
    println!(
        "erf_gelu_wgpu_throughput repeat={} total_ms={:.4} avg_ms={:.4} scope=encode_submit_gpu_wait_no_copyback",
        repeat,
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1000.0 / repeat as f64,
    );

    let bytes = x_bytes;
    let staging_erf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging_erf"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let staging_gelu = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging_gelu"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copy"),
    });
    encoder.copy_buffer_to_buffer(&erf_buf, 0, &staging_erf, 0, bytes);
    encoder.copy_buffer_to_buffer(&gelu_buf, 0, &staging_gelu, 0, bytes);
    queue.submit(Some(encoder.finish()));

    let erf_slice = staging_erf.slice(..);
    let gelu_slice = staging_gelu.slice(..);
    let (sender_erf, receiver_erf) = futures_intrusive::channel::shared::oneshot_channel();
    let (sender_gelu, receiver_gelu) = futures_intrusive::channel::shared::oneshot_channel();
    erf_slice.map_async(wgpu::MapMode::Read, move |v| sender_erf.send(v).unwrap());
    gelu_slice.map_async(wgpu::MapMode::Read, move |v| sender_gelu.send(v).unwrap());
    device.poll(wgpu::Maintain::Wait);
    receiver_erf.receive().await.context("map erf receive")??;
    receiver_gelu
        .receive()
        .await
        .context("map gelu receive")??;
    let erf = bytemuck::cast_slice(erf_slice.get_mapped_range().as_ref()).to_vec();
    let gelu = bytemuck::cast_slice(gelu_slice.get_mapped_range().as_ref()).to_vec();
    Ok((erf, gelu))
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let fixture_dir = PathBuf::from(args.next().unwrap_or_else(|| "../fixtures/erf_gelu".into()));
    let mut repeat = 10usize;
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
    let manifest: Manifest =
        serde_json::from_str(&fs::read_to_string(fixture_dir.join("manifest.json"))?)?;
    let n = manifest
        .meta
        .get("n")
        .and_then(|v| v.as_u64())
        .context("missing meta.n")? as usize;
    let x_entry = get(&manifest.inputs, "x")?;
    if x_entry.shape != [n] {
        bail!("x shape mismatch: expected [{n}], got {:?}", x_entry.shape);
    }
    let erf_entry = get(&manifest.reference, "erf_x_over_sqrt2")?;
    let gelu_entry = get(&manifest.reference, "gelu")?;
    if erf_entry.shape != [n] || gelu_entry.shape != [n] {
        bail!("reference shape mismatch");
    }
    let x = load_f32(&fixture_dir, x_entry)?;
    let ref_erf = load_f32(&fixture_dir, erf_entry)?;
    let ref_gelu = load_f32(&fixture_dir, gelu_entry)?;
    println!(
        "erf_gelu_runner fixture={} n={} repeat={}",
        fixture_dir.display(),
        n,
        repeat
    );
    let (erf, gelu) = pollster::block_on(run_wgpu(&x, repeat))?;
    let ok_erf = compare("wgpu_erf", &erf, &ref_erf, 1e-5, 1e-5);
    let ok_gelu = compare("wgpu_gelu", &gelu, &ref_gelu, 1e-5, 1e-5);
    if !(ok_erf && ok_gelu) {
        bail!("erf/gelu validation failed");
    }
    Ok(())
}
