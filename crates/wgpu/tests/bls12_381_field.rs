//! The emitted BLS12-381 WGSL, run through wgpu on this machine's GPU and checked bit for bit
//! against the CPU raw layer.
//!
//! The source is `snarkrs_gpu_layout::bls12_381::emit::probe::module(Wgsl, ..)`, in both
//! point spellings and both `Fq2` spellings, on a device held to `Limits::default()` (the
//! browser floor) with `STRICT_WEBGPU_COMPLIANCE`, as `tests/field.rs` does for BN254. Every
//! probe runs the shared oracle's edge and random cases.
//!
//! `bls12_381_wgsl_throughput` (ignored) times the dependent-chain bench kernels beside the
//! same chains over `gen::field`'s BN254 `fq_mul` and `fq2_mul`. Run it alone, under the
//! machine's bench lock.

use std::time::Instant;

use snarkrs_gpu_layout::bls12_381::emit::probe::{cases, module, Ty, BENCHES, PROBES};
use snarkrs_gpu_layout::bls12_381::emit::{Dialect, Options, PointStyle};
use snarkrs_wgpu::gen::{field_module, Variant};

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    module: wgpu::ShaderModule,
    pl: wgpu::PipelineLayout,
}

impl Gpu {
    fn new(src: &str) -> Self {
        pollster::block_on(async {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
            desc.flags |= wgpu::InstanceFlags::STRICT_WEBGPU_COMPLIANCE;
            let instance = wgpu::Instance::new(desc);
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .expect("no wgpu adapter");
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("bls12_381 field test"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                })
                .await
                .expect("no wgpu device at Limits::default()");
            let t = Instant::now();
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bls12_381 probes"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            if let Some(e) = scope.pop().await {
                panic!("WGSL rejected: {e}");
            }
            println!(
                "{}: WGSL {:.0} KiB parsed in {:.2} s",
                adapter.get_info().name,
                src.len() as f64 / 1024.0,
                t.elapsed().as_secs_f64()
            );
            let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    entry(0, ro),
                    entry(1, ro),
                    entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    entry(3, wgpu::BufferBindingType::Uniform),
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            Self {
                device,
                queue,
                layout,
                module,
                pl,
            }
        })
    }

    fn pipeline(&self, entry: &str) -> wgpu::ComputePipeline {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let p = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&self.pl),
                module: &self.module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("pipeline {entry}: {e}");
        }
        p
    }

    /// One dispatch of `threads` over the probe ABI; `out_words` of `O` and the wall time.
    fn run(
        &self,
        pipe: &wgpu::ComputePipeline,
        a: &[u32],
        b: &[u32],
        p: [u32; 4],
        threads: usize,
        out_words: usize,
    ) -> (Vec<u32>, f64) {
        use wgpu::util::DeviceExt as _;
        let dev = &self.device;
        let mk = |data: &[u32], usage| {
            let data = if data.is_empty() { &[0u32][..] } else { data };
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage,
            })
        };
        let (ba, bb) = (
            mk(a, wgpu::BufferUsages::STORAGE),
            mk(b, wgpu::BufferUsages::STORAGE),
        );
        let bp = mk(&p, wgpu::BufferUsages::UNIFORM);
        let bytes = (4 * out_words.max(1)) as u64;
        let bo = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ba.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bp.as_entire_binding(),
                },
            ],
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(threads.div_ceil(64) as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&bo, 0, &staging, 0, bytes);
        let t = Instant::now();
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let dt = t.elapsed().as_secs_f64();
        let data = slice.get_mapped_range().unwrap();
        let out = bytemuck::cast_slice::<u8, u32>(&data)[..out_words].to_vec();
        drop(data);
        staging.unmap();
        (out, dt)
    }
}

fn check(o: Options) {
    let gpu = Gpu::new(&module(Dialect::Wgsl, &o));
    let mut checked = 0;
    let t = Instant::now();
    for (k, p) in PROBES.iter().enumerate() {
        let pipe = gpu.pipeline(p.name);
        for c in cases(p, 2048, 0x76A1 + k as u64) {
            let (got, _) = gpu.run(
                &pipe,
                &c.a,
                &c.b,
                [c.n as u32, 0, c.z, 0],
                c.n,
                c.want.len(),
            );
            let w = p.out.words();
            for i in 0..c.n {
                assert_eq!(
                    got[i * w..(i + 1) * w],
                    c.want[i * w..(i + 1) * w],
                    "{} ({}) kind {} element {i}",
                    p.name,
                    o.tag(),
                    c.z
                );
            }
            checked += c.n;
        }
    }
    println!(
        "{}: {checked} probe elements bit-equal to the CPU in {:.1} s",
        o.tag(),
        t.elapsed().as_secs_f64()
    );
}

#[test]
fn bls12_381_wgsl_matches_the_cpu_default() {
    check(Options::default_for(Dialect::Wgsl));
}

/// The browser's default: the VM's register file a private variable of the module.
#[test]
fn bls12_381_wgsl_matches_the_cpu_private_registers() {
    check(Options {
        wgsl_private_regs: true,
        ..Options::default_for(Dialect::Wgsl)
    });
}

#[test]
fn bls12_381_wgsl_matches_the_cpu_straight_inline() {
    check(Options {
        point_style: PointStyle::Straight,
        fq2_one_site: false,
        fq_mul_rolled: false,
        wgsl_split16: true,
        wgsl_private_regs: false,
    });
}

/// The 32-bit CIOS words the 16-bit limbs replaced, rolled and not, the first over the
/// VM's local register file.
#[test]
fn bls12_381_wgsl_matches_the_cpu_cios() {
    check(Options {
        wgsl_split16: false,
        wgsl_private_regs: false,
        ..Options::default_for(Dialect::Wgsl)
    });
    check(Options {
        point_style: PointStyle::Straight,
        fq2_one_site: false,
        fq_mul_rolled: false,
        wgsl_split16: false,
        wgsl_private_regs: false,
    });
}

/// 256 seed elements of `t` from the oracle's random block.
fn seeds(t: Ty) -> Vec<u32> {
    let p = PROBES
        .iter()
        .find(|p| p.a == t || p.b == t)
        .unwrap_or_else(|| panic!("no probe over {t:?}"));
    let c = &cases(p, 300, 0xBE7C)[0];
    let w = if p.a == t { &c.a } else { &c.b };
    w[w.len() - 256 * t.words()..].to_vec()
}

fn rate(
    gpu: &Gpu,
    name: &str,
    a: &[u32],
    b: &[u32],
    words: usize,
    threads: usize,
    iters: u32,
) -> f64 {
    let pipe = gpu.pipeline(name);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let (_, dt) = gpu.run(
            &pipe,
            a,
            b,
            [threads as u32, iters, 0, 0],
            threads,
            threads * words,
        );
        best = best.min(dt);
    }
    threads as f64 * f64::from(iters) / best
}

/// BN254 chains over `gen::field`'s prelude, the same ABI.
fn bn254_bench_module() -> String {
    let mut s = field_module(Variant::Cios32Unrolled);
    s.push_str(
        "@group(0) @binding(0) var<storage, read> A: array<u32>;\n\
         @group(0) @binding(1) var<storage, read> B: array<u32>;\n\
         @group(0) @binding(2) var<storage, read_write> O: array<u32>;\n\
         @group(0) @binding(3) var<uniform> P: vec4<u32>;\n",
    );
    let ld = |v: &str, buf: &str, at: &str, fq2: bool| {
        let mut s = String::new();
        if fq2 {
            s += &format!("    var {v}: Fq2;\n");
            for k in 0..8 {
                s += &format!("    {v}.c0[{k}] = {buf}[({at}) * 16u + {k}u];\n");
                s += &format!("    {v}.c1[{k}] = {buf}[({at}) * 16u + {}u];\n", k + 8);
            }
        } else {
            s += &format!("    var {v}: Fq;\n");
            for k in 0..8 {
                s += &format!("    {v}[{k}] = {buf}[({at}) * 8u + {k}u];\n");
            }
        }
        s
    };
    for (name, fq2, f) in [
        ("bn_bench_fq_mul", false, "fq_mul"),
        ("bn_bench_fq2_mul", true, "fq2_mul"),
    ] {
        s += &format!(
            "@compute @workgroup_size(64)\nfn {name}(@builtin(global_invocation_id) g3: vec3<u32>) {{\n    let gid = g3.x;\n    if (gid >= P.x) {{ return; }}\n"
        );
        s += &ld("x", "A", "gid & 255u", fq2);
        s += &ld("y", "B", "(gid + 1u) & 255u", fq2);
        s += &format!("    for (var i = 0u; i < P.y; i = i + 1u) {{ x = {f}(x, y); }}\n");
        if fq2 {
            for k in 0..8 {
                s += &format!(
                    "    O[gid * 16u + {k}u] = x.c0[{k}];\n    O[gid * 16u + {}u] = x.c1[{k}];\n",
                    k + 8
                );
            }
        } else {
            for k in 0..8 {
                s += &format!("    O[gid * 8u + {k}u] = x[{k}];\n");
            }
        }
        s += "}\n";
    }
    s
}

#[test]
#[ignore = "GPU timing; run alone under the bench lock"]
fn bls12_381_wgsl_throughput() {
    let threads = 1 << 18;
    let mut rows = Vec::new();
    for o in [
        Options::default_for(Dialect::Wgsl),
        Options {
            wgsl_private_regs: true,
            ..Options::default_for(Dialect::Wgsl)
        },
        Options {
            wgsl_split16: false,
            ..Options::default_for(Dialect::Wgsl)
        },
        Options {
            point_style: PointStyle::Straight,
            fq2_one_site: false,
            fq_mul_rolled: false,
            wgsl_split16: false,
            wgsl_private_regs: false,
        },
        Options {
            fq_mul_rolled: false,
            ..Options::default_for(Dialect::Wgsl)
        },
        Options {
            fq_mul_rolled: false,
            wgsl_split16: false,
            ..Options::default_for(Dialect::Wgsl)
        },
    ] {
        let gpu = Gpu::new(&module(Dialect::Wgsl, &o));
        for b in BENCHES {
            let iters = match b.a {
                Ty::Fq | Ty::Fr => 256,
                Ty::Fq2 => 64,
                _ => 8,
            };
            let r = rate(
                &gpu,
                b.name,
                &seeds(b.a),
                &seeds(b.b),
                b.a.words(),
                threads,
                iters,
            );
            rows.push((
                format!(
                    "BLS {} ({})",
                    b.name.trim_start_matches("bls_bench_"),
                    o.tag()
                ),
                r,
            ));
        }
    }
    // BN254 seeds: any canonical limbs; the low halves of BLS Fq seeds with the top limb
    // cleared are canonical BN254 values.
    let fq: Vec<u32> = seeds(Ty::Fq)
        .chunks(12)
        .flat_map(|c| {
            let mut v = c[..8].to_vec();
            v[7] &= 0x0fff_ffff;
            v
        })
        .collect();
    let fq2: Vec<u32> = fq.iter().chain(&fq).copied().collect();
    let gpu = Gpu::new(&bn254_bench_module());
    rows.push((
        "BN254 fq_mul (gen::field)".into(),
        rate(&gpu, "bn_bench_fq_mul", &fq, &fq, 8, threads, 256),
    ));
    rows.push((
        "BN254 fq2_mul (gen::field)".into(),
        rate(&gpu, "bn_bench_fq2_mul", &fq2, &fq2, 16, threads, 64),
    ));

    println!("\n{threads} threads, dependent chains, best of 5:");
    for (label, r) in &rows {
        println!("  {label:<78} {:>9.1} M/s", r / 1e6);
    }
}
