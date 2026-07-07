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
    _pad0: u32,
    memory_scale: f32,
    decay_min: f32,
    decay_max: f32,
    write_scale: f32,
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
    memory_scale: f32,
    memory_decay_min: f32,
    memory_decay_max: f32,
    seed: u64,
    #[allow(dead_code)]
    boundary_mode: Option<String>,
}
#[derive(Debug, Deserialize)]
struct Manifest {
    meta: Meta,
    inputs: HashMap<String, TensorEntry>,
    weights: HashMap<String, TensorEntry>,
    reference: HashMap<String, TensorEntry>,
}

fn elem_count(shape: &[usize]) -> usize {
    shape.iter().product()
}
fn load_manifest(dir: &Path) -> Result<Manifest> {
    Ok(serde_json::from_str(&fs::read_to_string(
        dir.join("manifest.json"),
    )?)?)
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
fn rms_norm_vec(x: &[f32], out: &mut [f32]) {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32 + 1e-6).sqrt();
    for (o, v) in out.iter_mut().zip(x) {
        *o = *v / rms;
    }
}
fn linear_vec(input: &[f32], weight: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    let d = input.len();
    for r in 0..d {
        let mut a = 0.0;
        for c in 0..d {
            a += weight[idx2(r, c, d)] * input[c];
        }
        out[r] = a + bias.map(|b| b[r]).unwrap_or(0.0);
    }
}

struct FixtureData {
    manifest: Manifest,
    u: Vec<f32>,
    proposal: Vec<f32>,
    context: Vec<f32>,
    memory_boundary: Vec<f32>,
    w_key: Vec<f32>,
    w_value: Vec<f32>,
    w_decay: Vec<f32>,
    w_gate: Vec<f32>,
    b_gate: Vec<f32>,
    w_out: Vec<f32>,
    norm_mem_weight: Vec<f32>,
    write_scale_logit: f32,
    ref_read: Vec<f32>,
    ref_memory: Vec<f32>,
}
fn load_fixture(dir: &Path) -> Result<FixtureData> {
    let manifest = load_manifest(dir)?;
    let inputs = &manifest.inputs;
    let weights = &manifest.weights;
    let reference = &manifest.reference;
    let b = manifest.meta.batch_size;
    let t = manifest.meta.seq_len;
    let d = manifest.meta.d_model;
    if b == 0 || t == 0 || d == 0 {
        bail!("batch_size, seq_len, and d_model must be non-zero");
    }
    checked_product(&[b, t, d], "B*T*D")?;
    checked_product(&[d, d], "D*D")?;

    for key in ["u", "proposal", "context"] {
        expect_shape(get(inputs, key)?, key, &[b, t, d])?;
    }
    expect_shape(get(inputs, "memory_boundary")?, "memory_boundary", &[b, d])?;
    for key in [
        "memory_key_weight",
        "memory_value_weight",
        "memory_decay_weight",
        "memory_gate_weight",
        "memory_out_weight",
    ] {
        expect_shape(get(weights, key)?, key, &[d, d])?;
    }
    for key in ["memory_gate_bias", "norm_mem_weight"] {
        expect_shape(get(weights, key)?, key, &[d])?;
    }
    expect_shape(
        get(weights, "memory_write_scale_logit")?,
        "memory_write_scale_logit",
        &[1],
    )?;
    expect_shape(get(reference, "read_seq")?, "read_seq", &[b, t, d])?;
    expect_shape(get(reference, "memory_seq")?, "memory_seq", &[b, t, d])?;
    expect_shape(
        get(reference, "memory_state_out")?,
        "memory_state_out",
        &[b, d],
    )?;

    let write_scale = load_f32(dir, get(weights, "memory_write_scale_logit")?)?;
    Ok(FixtureData {
        u: load_f32(dir, get(inputs, "u")?)?,
        proposal: load_f32(dir, get(inputs, "proposal")?)?,
        context: load_f32(dir, get(inputs, "context")?)?,
        memory_boundary: load_f32(dir, get(inputs, "memory_boundary")?)?,
        w_key: load_f32(dir, get(weights, "memory_key_weight")?)?,
        w_value: load_f32(dir, get(weights, "memory_value_weight")?)?,
        w_decay: load_f32(dir, get(weights, "memory_decay_weight")?)?,
        w_gate: load_f32(dir, get(weights, "memory_gate_weight")?)?,
        b_gate: load_f32(dir, get(weights, "memory_gate_bias")?)?,
        w_out: load_f32(dir, get(weights, "memory_out_weight")?)?,
        norm_mem_weight: load_f32(dir, get(weights, "norm_mem_weight")?)?,
        write_scale_logit: write_scale[0],
        ref_read: load_f32(dir, get(reference, "read_seq")?)?,
        ref_memory: load_f32(dir, get(reference, "memory_seq")?)?,
        manifest,
    })
}

fn run_cpu(data: &FixtureData) -> (Vec<f32>, Vec<f32>) {
    let bsz = data.manifest.meta.batch_size;
    let seq_len = data.manifest.meta.seq_len;
    let d_model = data.manifest.meta.d_model;
    let mut read_seq = vec![0.0; bsz * seq_len * d_model];
    let mut memory_seq = vec![0.0; bsz * seq_len * d_model];
    let write_scale = sigmoid(data.write_scale_logit);
    let mut pu = vec![0.0; d_model];
    let mut npu = vec![0.0; d_model];
    let mut ctx = vec![0.0; d_model];
    let mut nctx = vec![0.0; d_model];
    let mut source = vec![0.0; d_model];
    let mut kr = vec![0.0; d_model];
    let mut vr = vec![0.0; d_model];
    let mut dr = vec![0.0; d_model];
    let mut gr = vec![0.0; d_model];
    let mut ns = vec![0.0; d_model];
    let mut out = vec![0.0; d_model];
    for b in 0..bsz {
        let mut state = data.memory_boundary[b * d_model..(b + 1) * d_model].to_vec();
        for t in 0..seq_len {
            for d in 0..d_model {
                let off = idx3(b, t, d, seq_len, d_model);
                pu[d] = data.proposal[off] + data.u[off];
                ctx[d] = data.context[off];
            }
            rms_norm_vec(&pu, &mut npu);
            rms_norm_vec(&ctx, &mut nctx);
            for d in 0..d_model {
                source[d] = npu[d] + nctx[d];
            }
            linear_vec(&source, &data.w_key, None, &mut kr);
            linear_vec(&source, &data.w_value, None, &mut vr);
            linear_vec(&source, &data.w_decay, None, &mut dr);
            linear_vec(&source, &data.w_gate, Some(&data.b_gate), &mut gr);
            for d in 0..d_model {
                let decay = data.manifest.meta.memory_decay_min
                    + (data.manifest.meta.memory_decay_max - data.manifest.meta.memory_decay_min)
                        * sigmoid(dr[d]);
                state[d] = decay * state[d] + write_scale * softplus(kr[d]) * vr[d].tanh();
                memory_seq[idx3(b, t, d, seq_len, d_model)] = state[d];
            }
            rms_norm_vec(&state, &mut ns);
            for d in 0..d_model {
                ns[d] *= data.norm_mem_weight[d];
            }
            linear_vec(&ns, &data.w_out, None, &mut out);
            for d in 0..d_model {
                read_seq[idx3(b, t, d, seq_len, d_model)] =
                    data.manifest.meta.memory_scale * sigmoid(gr[d]) * out[d];
            }
        }
    }
    (read_seq, memory_seq)
}

fn pack_inputs(data: &FixtureData) -> Vec<f32> {
    let mut v = Vec::new();
    v.extend(&data.u);
    v.extend(&data.proposal);
    v.extend(&data.context);
    v.extend(&data.memory_boundary);
    v
}
fn pack_weights(data: &FixtureData) -> Vec<f32> {
    let mut v = Vec::new();
    v.extend(&data.w_key);
    v.extend(&data.w_value);
    v.extend(&data.w_decay);
    v.extend(&data.w_gate);
    v.extend(&data.b_gate);
    v.extend(&data.w_out);
    v.extend(&data.norm_mem_weight);
    v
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

fn validate_wgpu_shape(data: &FixtureData, adapter_limits: &wgpu::Limits) -> Result<()> {
    let b = data.manifest.meta.batch_size;
    let t = data.manifest.meta.seq_len;
    let d = data.manifest.meta.d_model;
    let n3 = checked_product(&[b, t, d], "B*T*D")?;
    let nd2 = checked_product(&[d, d], "D*D")?;
    for (name, value) in [
        ("batch_size", b),
        ("seq_len", t),
        ("d_model", d),
        ("B*T*D", n3),
        ("D*D", nd2),
    ] {
        u32::try_from(value).with_context(|| format!("{name} does not fit in u32"))?;
    }

    let workgroups_x = checked_product(&[b, t], "B*T workgroups")?.div_ceil(8);
    let workgroups_y_8 = d.div_ceil(8);
    let workgroups_y_64 = d.div_ceil(64);
    let max_wg = adapter_limits.max_compute_workgroups_per_dimension as usize;
    for (name, value) in [
        ("source/project/read workgroups x", workgroups_x),
        ("source/project/read workgroups y", workgroups_y_8),
        ("scan workgroups x", b),
        ("scan workgroups y", workgroups_y_64),
    ] {
        if value > max_wg {
            bail!("{name}={value} exceeds max_compute_workgroups_per_dimension={max_wg}");
        }
    }

    let storage_limit = adapter_limits.max_storage_buffer_binding_size as u64;
    let input_len = checked_product(&[3, n3], "packed inputs 3*n3")?
        .checked_add(checked_product(&[b, d], "boundary B*D")?)
        .context("packed inputs length overflow")?;
    let weight_len = checked_product(&[5, nd2], "packed weight matrices 5*D*D")?
        .checked_add(checked_product(&[2, d], "packed vectors 2*D")?)
        .context("packed weights length overflow")?;
    for (name, len) in [
        ("inputs", input_len),
        ("weights", weight_len),
        ("scratch", checked_product(&[5, n3], "scratch 5*n3")?),
        ("outputs", checked_product(&[2, n3], "outputs 2*n3")?),
    ] {
        let bytes = bytes_len_f32(len, name)?;
        if bytes > storage_limit {
            bail!("{name} buffer {bytes} bytes exceeds max_storage_buffer_binding_size={storage_limit}");
        }
    }
    Ok(())
}

async fn run_wgpu(data: &FixtureData, repeat: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = data.manifest.meta.batch_size as u32;
    let t = data.manifest.meta.seq_len as u32;
    let d = data.manifest.meta.d_model as u32;
    let n3 = (b * t * d) as usize;
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .context("request adapter")?;
    validate_wgpu_shape(data, &adapter.limits())?;
    let limits = wgpu::Limits::downlevel_defaults();
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("fpm-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
            },
            None,
        )
        .await?;
    let shape = ShapeUniform {
        batch_size: b,
        seq_len: t,
        d_model: d,
        _pad0: 0,
        memory_scale: data.manifest.meta.memory_scale,
        decay_min: data.manifest.meta.memory_decay_min,
        decay_max: data.manifest.meta.memory_decay_max,
        write_scale: sigmoid(data.write_scale_logit),
    };
    let inputs = pack_inputs(data);
    let weights = pack_weights(data);
    let scratch = vec![0.0f32; 5 * n3];
    let outputs = vec![0.0f32; 2 * n3];
    let shape_bytes = u64::try_from(std::mem::size_of::<ShapeUniform>()).context("shape bytes")?;
    let inputs_bytes = bytes_len_f32(inputs.len(), "inputs")?;
    let weights_bytes = bytes_len_f32(weights.len(), "weights")?;
    let scratch_bytes = bytes_len_f32(scratch.len(), "scratch")?;
    let outputs_bytes = bytes_len_f32(outputs.len(), "outputs")?;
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
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fpm-memory-scan"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../kernels/fpm_memory_scan.wgsl").into()),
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
    let p_source = make_pipeline("fpm_source_main");
    let p_project = make_pipeline("fpm_project_main");
    let p_scan = make_pipeline("fpm_scan_main");
    let p_read = make_pipeline("fpm_read_main");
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
    let out_bytes = (outputs.len() * std::mem::size_of::<f32>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dispatch_once = |encoder: &mut wgpu::CommandEncoder| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fpm-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&p_source);
        pass.dispatch_workgroups(((b * t) + 7) / 8, (d + 7) / 8, 1);
        pass.set_pipeline(&p_project);
        pass.dispatch_workgroups(((b * t) + 7) / 8, (d + 7) / 8, 1);
        pass.set_pipeline(&p_scan);
        pass.dispatch_workgroups(b, (d + 63) / 64, 1);
        pass.set_pipeline(&p_read);
        pass.dispatch_workgroups(((b * t) + 7) / 8, (d + 7) / 8, 1);
    };

    let mut warmup = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("warmup-encoder"),
    });
    dispatch_once(&mut warmup);
    queue.submit(Some(warmup.finish()));
    device.poll(wgpu::Maintain::Wait);

    let repeat = repeat.max(1);
    let start = Instant::now();
    for _ in 0..repeat {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("timed-encoder"),
        });
        dispatch_once(&mut encoder);
        queue.submit(Some(encoder.finish()));
    }
    device.poll(wgpu::Maintain::Wait);
    let elapsed = start.elapsed();
    println!(
        "wgpu_queued_dispatch_throughput repeat={} total_ms={:.4} avg_ms={:.4} scope=encode_submit_gpu_wait_no_copyback",
        repeat,
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1000.0 / repeat as f64,
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copy-encoder"),
    });
    encoder.copy_buffer_to_buffer(&outputs_buf, 0, &staging, 0, out_bytes);
    queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
    slice.map_async(wgpu::MapMode::Read, move |v| sender.send(v).unwrap());
    device.poll(wgpu::Maintain::Wait);
    receiver.receive().await.context("map receive")??;
    let mapped = slice.get_mapped_range();
    let all: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    staging.unmap();
    let memory = all[0..n3].to_vec();
    let read = all[n3..2 * n3].to_vec();
    Ok((read, memory))
}

fn metrics(diff: &[f32]) -> (f32, f32, usize) {
    let mut max = 0.0;
    let mut max_i = 0usize;
    let mut sum = 0.0;
    for (i, &v) in diff.iter().enumerate() {
        let a = v.abs();
        if a > max {
            max = a;
            max_i = i;
        }
        sum += v * v;
    }
    (max, (sum / diff.len().max(1) as f32).sqrt(), max_i)
}
fn compare(name: &str, got: &[f32], reference: &[f32], atol: f32, rtol: f32) -> bool {
    let diff: Vec<f32> = got.iter().zip(reference).map(|(a, b)| a - b).collect();
    let (m, r, max_i) = metrics(&diff);
    let ok = got
        .iter()
        .zip(reference)
        .all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs());
    println!(
        "{name}_ok={} {name}_max_abs={:.8e} {name}_rms={:.8e} {name}_max_index={}",
        ok as u8, m, r, max_i
    );
    ok
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let fixture_dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "../fixtures/fpm_memory_scan".into()),
    );
    let mode = args.next().unwrap_or_else(|| "both".into());
    let mut repeat = 1usize;
    while let Some(arg) = args.next() {
        if arg == "--repeat" {
            repeat = args
                .next()
                .context("--repeat requires a value")?
                .parse()
                .context("invalid --repeat")?;
        } else {
            bail!("unknown argument {arg}");
        }
    }
    let data = load_fixture(&fixture_dir)?;
    println!(
        "fpm_runner fixture={} seed={} batch={} seq_len={} d_model={} mode={} repeat={}",
        fixture_dir.display(),
        data.manifest.meta.seed,
        data.manifest.meta.batch_size,
        data.manifest.meta.seq_len,
        data.manifest.meta.d_model,
        mode,
        repeat
    );
    if mode == "cpu" || mode == "both" {
        let (cpu_read, cpu_mem) = run_cpu(&data);
        let ok1 = compare("cpu_read", &cpu_read, &data.ref_read, 1e-5, 1e-4);
        let ok2 = compare("cpu_memory", &cpu_mem, &data.ref_memory, 1e-5, 1e-4);
        if !(ok1 && ok2) {
            bail!("cpu validation failed");
        }
    }
    if mode == "wgpu" || mode == "both" {
        let (gpu_read, gpu_mem) = pollster::block_on(run_wgpu(&data, repeat))?;
        let ok1 = compare("wgpu_read", &gpu_read, &data.ref_read, 1e-4, 1e-3);
        let ok2 = compare("wgpu_memory", &gpu_mem, &data.ref_memory, 1e-4, 1e-3);
        if !(ok1 && ok2) {
            bail!("wgpu validation failed");
        }
    }
    Ok(())
}
