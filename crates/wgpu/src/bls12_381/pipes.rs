//! Compiled BLS12-381 modules, their per-entry layouts, and the small encoding helpers
//! every stage uses: bind groups by binding number, 2-D dispatches past 65,535
//! workgroups, and one uniform slot per dispatch.

use std::collections::HashMap;

use snarkrs_gpu_layout::bls12_381::emit::{Group, Options};
use snarkrs_groth16::ProveError;

use super::gen::{self, bind, entry};
use crate::device::{bad, WgpuBackend};
use crate::pipelines::Kernels;

/// What a binding is.
#[derive(Clone, Copy)]
pub(crate) enum B {
    Ro,
    Rw,
    Uniform,
}

fn layout_entry(binding: u32, b: B) -> wgpu::BindGroupLayoutEntry {
    let ty = match b {
        B::Ro => wgpu::BufferBindingType::Storage { read_only: true },
        B::Rw => wgpu::BufferBindingType::Storage { read_only: false },
        B::Uniform => wgpu::BufferBindingType::Uniform,
    };
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// One compiled module and, per entry point, the bind group layout it was built against.
pub struct Module {
    kernels: Kernels,
    layouts: HashMap<&'static str, wgpu::BindGroupLayout>,
}

impl Module {
    fn build(
        device: &WgpuBackend,
        label: &str,
        source: &str,
        entries: &[(&'static str, &[(u32, B)])],
    ) -> Result<Self, ProveError> {
        let dev = device.device();
        let mut layouts = HashMap::new();
        let mut pls = Vec::new();
        for (name, binds) in entries {
            let e: Vec<_> = binds.iter().map(|&(n, b)| layout_entry(n, b)).collect();
            let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(name),
                entries: &e,
            });
            let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            layouts.insert(*name, bgl);
            pls.push((*name, pl));
        }
        let paired: Vec<(&str, &wgpu::PipelineLayout)> = pls.iter().map(|(n, p)| (*n, p)).collect();
        let kernels = Kernels::build_with_layouts(device, label, source, &paired)?;
        Ok(Self { kernels, layouts })
    }

    pub fn kernels(&self) -> &Kernels {
        &self.kernels
    }

    /// A bind group for `entry` over `(binding, buffer slice)` pairs.
    pub(crate) fn bind(
        &self,
        device: &WgpuBackend,
        entry: &str,
        res: &[(u32, wgpu::BufferBinding<'_>)],
    ) -> Result<wgpu::BindGroup, ProveError> {
        let layout = self
            .layouts
            .get(entry)
            .ok_or_else(|| bad(format!("no layout for {entry}")))?;
        let entries: Vec<_> = res
            .iter()
            .map(|(n, b)| wgpu::BindGroupEntry {
                binding: *n,
                resource: wgpu::BindingResource::Buffer(b.clone()),
            })
            .collect();
        Ok(device
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout,
                entries: &entries,
            }))
    }

    pub(crate) fn pipeline(&self, entry: &str) -> Result<&wgpu::ComputePipeline, ProveError> {
        self.kernels.get(entry)
    }
}

/// The integer module for one NTT block size.
pub fn int_module(device: &WgpuBackend, o: &Options, local_log: u32) -> Result<Module, ProveError> {
    use bind::*;
    use B::*;
    let src = gen::int_module(o, local_log);
    Module::build(
        device,
        &format!("bls12_381 int (block 2^{local_log})"),
        &src,
        &[
            (
                entry::TO_STD,
                &[(TS_SRC, Ro), (TS_DST, Rw), (TS_P, Uniform)],
            ),
            (
                entry::GATHER,
                &[
                    (G_RP, Ro),
                    (G_SV, Ro),
                    (G_VAL, Ro),
                    (G_W, Ro),
                    (G_A, Rw),
                    (G_B, Rw),
                    (G_C, Rw),
                    (G_P, Uniform),
                ],
            ),
            (entry::DIF_WIDE, &[(N_X, Rw), (N_TWI, Ro), (N_P, Uniform)]),
            (entry::DIT_WIDE, &[(N_X, Rw), (N_TW, Ro), (N_P, Uniform)]),
            (entry::DIF_WIDE4, &[(N_X, Rw), (N_TWI, Ro), (N_P, Uniform)]),
            (entry::DIT_WIDE4, &[(N_X, Rw), (N_TW, Ro), (N_P, Uniform)]),
            (
                entry::NTT_LOCAL,
                &[
                    (N_X, Rw),
                    (N_TW, Ro),
                    (N_TWI, Ro),
                    (N_COSET, Ro),
                    (N_P, Uniform),
                ],
            ),
            (
                entry::POINTWISE,
                &[
                    (PW_A, Ro),
                    (PW_B, Ro),
                    (PW_C, Ro),
                    (PW_H, Rw),
                    (PW_P, Uniform),
                ],
            ),
            (
                entry::COUNT,
                &[(D_SA, Ro), (D_SB, Ro), (D_CNT, Rw), (D_P, Uniform)],
            ),
            (
                entry::SCAN_BLOCKS,
                &[(S_CNT, Ro), (S_OFF, Rw), (S_BLK, Rw), (S_P, Uniform)],
            ),
            (entry::SCAN_TOP, &[(S_BLK, Rw), (S_TOT, Rw), (S_P, Uniform)]),
            (
                entry::SCATTER,
                &[
                    (D_SA, Ro),
                    (D_SB, Ro),
                    (X_OFF, Ro),
                    (X_BLK, Ro),
                    (X_FILL, Rw),
                    (X_KEYS, Rw),
                    (X_ENT, Rw),
                    (D_P, Uniform),
                ],
            ),
        ],
    )
}

/// The point module for `g`.
pub fn point_module(device: &WgpuBackend, o: &Options, g: Group) -> Result<Module, ProveError> {
    use bind::*;
    use B::*;
    let src = gen::point_module(o, g);
    let seg0: &'static str = leak(gen::point_entry(g, "seg0"));
    let segp: &'static str = leak(gen::point_entry(g, "segp"));
    let reduce: &'static str = leak(gen::point_entry(g, "reduce"));
    Module::build(
        device,
        &format!("bls12_381 {} points ({})", g.lo(), o.tag()),
        &src,
        &[
            (
                seg0,
                &[
                    (KEYS, Ro),
                    (ENT, Ro),
                    (BASES, Ro),
                    (TOT, Ro),
                    (OUT, Rw),
                    (SKEYS, Rw),
                    (SPTS, Rw),
                    (SP, Uniform),
                ],
            ),
            (
                segp,
                &[
                    (PKEYS, Ro),
                    (PPTS, Ro),
                    (OUT, Rw),
                    (SKEYS, Rw),
                    (SPTS, Rw),
                    (SP, Uniform),
                ],
            ),
            (
                reduce,
                &[(BK, Ro), (CNTR, Ro), (SKEYS, Rw), (SPTS, Rw), (RP, Uniform)],
            ),
        ],
    )
}

/// Entry names are built per group once per process; a `&'static str` keeps the layout
/// map's keys simple.
fn leak(s: String) -> &'static str {
    use std::sync::Mutex;
    static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap();
    if let Some(n) = names.iter().find(|n| **n == s) {
        return n;
    }
    let n: &'static str = Box::leak(s.into_boxed_str());
    names.push(n);
    n
}

/// `(x, y)` workgroups covering at least `groups`, with `x` at most 65,535. Every kernel
/// that can be dispatched past that bounds-checks its linear index.
pub(crate) fn grid(groups: u32) -> (u32, u32) {
    const MAX: u32 = 65_535;
    if groups <= MAX {
        (groups.max(1), 1)
    } else {
        (MAX, groups.div_ceil(MAX))
    }
}

pub(crate) fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    pipe: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    groups: u32,
) {
    let (x, y) = grid(groups);
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(x, y, 1);
}

/// Uniform slots for one submission: every dispatch gets its own 256-byte slot, written by
/// one `write_buffer` before the submit.
pub(crate) struct Params {
    data: Vec<u8>,
    cap: u64,
}

/// A storage or uniform binding offset must be a multiple of this.
pub(crate) const SLOT: u64 = 256;

impl Params {
    pub fn new(cap_slots: u64) -> Self {
        Self {
            data: Vec::new(),
            cap: cap_slots * SLOT,
        }
    }

    /// Byte offset of a new slot holding `p`.
    pub fn push(&mut self, p: [u32; 8]) -> Result<u64, ProveError> {
        let off = self.data.len() as u64;
        if off + SLOT > self.cap {
            return Err(bad(
                "a submission needs more parameter slots than allocated",
            ));
        }
        self.data.extend_from_slice(bytemuck::cast_slice(&p));
        self.data.resize((off + SLOT) as usize, 0);
        Ok(off)
    }

    pub fn write(&self, device: &WgpuBackend, buf: &wgpu::Buffer) {
        if !self.data.is_empty() {
            device.queue().write_buffer(buf, 0, &self.data);
        }
    }
}

/// A 32-byte uniform binding of slot `off` in `buf`.
pub(crate) fn uniform(buf: &wgpu::Buffer, off: u64) -> wgpu::BufferBinding<'_> {
    wgpu::BufferBinding {
        buffer: buf,
        offset: off,
        size: std::num::NonZeroU64::new(32),
    }
}

/// The whole of `buf`.
pub(crate) fn whole(buf: &wgpu::Buffer) -> wgpu::BufferBinding<'_> {
    buf.as_entire_buffer_binding()
}

/// The first `bytes` of `buf` (at least 4).
pub(crate) fn head(buf: &wgpu::Buffer, bytes: u64) -> wgpu::BufferBinding<'_> {
    wgpu::BufferBinding {
        buffer: buf,
        offset: 0,
        size: std::num::NonZeroU64::new(bytes.max(4).min(buf.size())),
    }
}

/// One submission's work in the only shape a seal can vouch for: blits first, then **one**
/// compute pass whose last dispatch is the seal's, then the copies out.
///
/// macOS aborts the compute pass that is running and nothing else in the command buffer
/// (`crate::readback::Seal`'s measurements), so a seal in a pass of its own passes over an
/// earlier pass that was cut short. Measured here before this existed: under load 30 on
/// this M2 Max, 1 in 12 to 1 in 30 `js_16x16_d32` MSM rounds came back wrong with no error,
/// in G1 and G2 alike, from submissions of three passes sealed in a fourth.
pub(crate) struct Steps<'m> {
    clears: Vec<(wgpu::Buffer, u64)>,
    steps: Vec<(&'m wgpu::ComputePipeline, wgpu::BindGroup, u32)>,
    copies: Vec<(wgpu::Buffer, u64, u64, u64)>,
}

impl<'m> Steps<'m> {
    pub fn new() -> Self {
        Self {
            clears: Vec::new(),
            steps: Vec::new(),
            copies: Vec::new(),
        }
    }

    /// Zero the first `bytes` of `buf` before the pass.
    pub fn clear(&mut self, buf: &wgpu::Buffer, bytes: u64) {
        self.clears.push((buf.clone(), bytes.next_multiple_of(4)));
    }

    pub fn push(&mut self, pipe: &'m wgpu::ComputePipeline, bg: wgpu::BindGroup, groups: u32) {
        self.steps.push((pipe, bg, groups));
    }

    /// Copy the first `bytes` of `src` to offset `dst_off` of the readback after the pass.
    pub fn copy(&mut self, src: &wgpu::Buffer, dst_off: u64, bytes: u64) {
        self.copy_at(src, 0, dst_off, bytes);
    }

    /// Copy `bytes` of `src` from `src_off` to offset `dst_off` of the readback after the
    /// pass.
    pub fn copy_at(&mut self, src: &wgpu::Buffer, src_off: u64, dst_off: u64, bytes: u64) {
        self.copies.push((src.clone(), src_off, dst_off, bytes));
    }

    /// Encodes it all into `enc`, sealed by `rb`'s seal.
    pub fn record(
        self,
        device: &WgpuBackend,
        enc: &mut wgpu::CommandEncoder,
        rb: &crate::readback::Readback,
    ) -> Result<(), ProveError> {
        for (b, bytes) in &self.clears {
            enc.clear_buffer(b, 0, Some(*bytes));
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (pipe, bg, groups) in &self.steps {
                dispatch(&mut pass, pipe, bg, *groups);
            }
            rb.seal().dispatch(device, &mut pass);
        }
        for (src, src_off, dst_off, bytes) in &self.copies {
            rb.copy_from_at(enc, src, *src_off, *dst_off, *bytes)?;
        }
        Ok(())
    }
}
