//! The emitted BLS12-381 field and point code, checked on the live device against the CPU
//! raw layer: `snarkrs_gpu_layout::bls12_381::emit::probe`'s module and oracle, in this
//! backend's own spelling. Async and on both targets, so a browser (Tint, WebKit, an
//! iPhone) can answer "does this device compute BLS12-381 right" before it is trusted with a
//! proof, which native `cargo test` cannot answer for it.

use snarkrs_gpu_layout::bls12_381::emit::probe::{cases, module, PROBES};
use snarkrs_gpu_layout::bls12_381::emit::{Dialect, Options};
use snarkrs_groth16::ProveError;
use wgpu::util::DeviceExt as _;

use crate::device::{bad, WgpuBackend};
use crate::readback::Readback;

/// What [`run`] found.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub tag: String,
    pub elements: usize,
    /// `(probe, kind, element)` of every mismatch, at most 32.
    pub failures: Vec<(String, u32, usize)>,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.failures.is_empty()
    }

    pub fn to_json(&self) -> String {
        let f: Vec<String> = self
            .failures
            .iter()
            .map(|(p, z, i)| format!("{{\"probe\":\"{p}\",\"kind\":{z},\"element\":{i}}}"))
            .collect();
        format!(
            "{{\"ok\":{},\"options\":\"{}\",\"elements\":{},\"failures\":[{}]}}",
            self.ok(),
            self.tag,
            self.elements,
            f.join(",")
        )
    }
}

/// Every probe with its edge cases and `random` random ones, in the spelling `o`.
pub async fn run(device: &WgpuBackend, o: &Options, random: usize) -> Result<Report, ProveError> {
    let dev = device.device();
    let src = module(Dialect::Wgsl, o);
    let shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bls12_381 probes"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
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
    let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, ro),
            entry(1, ro),
            entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            entry(3, wgpu::BufferBindingType::Uniform),
        ],
    });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let mut report = Report {
        tag: o.tag(),
        ..Default::default()
    };
    for (k, p) in PROBES.iter().enumerate() {
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(p.name),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some(p.name),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = device.take_error() {
            return Err(bad(format!("probe {} did not build: {e}", p.name)));
        }
        for c in cases(p, random, 0x76A1 + k as u64) {
            let mk = |data: &[u32], usage| {
                let data = if data.is_empty() { &[0u32][..] } else { data };
                dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(data),
                    usage,
                })
            };
            let (ba, bb) = (
                mk(&c.a, wgpu::BufferUsages::STORAGE),
                mk(&c.b, wgpu::BufferUsages::STORAGE),
            );
            let bp = mk(&[c.n as u32, 0, c.z, 0], wgpu::BufferUsages::UNIFORM);
            let bytes = (4 * c.want.len().max(1)) as u64;
            let bo = dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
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
            let rb = Readback::new(device, p.name, bytes)?;
            let mut enc = dev.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((c.n as u32).div_ceil(64).max(1), 1, 1);
                rb.seal().dispatch(device, &mut pass);
            }
            rb.copy_from(&mut enc, &bo, 0, bytes)?;
            let got = rb.submit_and_read(device, enc, bytes).await?;
            let got: &[u32] = bytemuck::cast_slice(&got);
            let w = p.out.words();
            for i in 0..c.n {
                if got[i * w..(i + 1) * w] != c.want[i * w..(i + 1) * w]
                    && report.failures.len() < 32
                {
                    report.failures.push((p.name.to_string(), c.z, i));
                }
            }
            report.elements += c.n;
        }
    }
    Ok(report)
}
