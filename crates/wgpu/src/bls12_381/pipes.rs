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
                    (G_ORDER, Ro),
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
    let segx: &'static str = leak(gen::point_entry(g, "segx"));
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
                    (STATE, Rw),
                    (SP, Uniform),
                ],
            ),
            (
                segx,
                &[
                    (KEYS, Ro),
                    (ENT, Ro),
                    (XB, Ro),
                    (TOT, Ro),
                    (OUT, Rw),
                    (SKEYS, Rw),
                    (SPTS, Rw),
                    (STATE, Rw),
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

    /// Ors `bits` into word `word` of the slot at byte offset `slot`.
    pub fn or_word(&mut self, slot: u64, word: usize, bits: u32) {
        let at = slot as usize + 4 * word;
        let w = u32::from_le_bytes(self.data[at..at + 4].try_into().unwrap()) | bits;
        self.data[at..at + 4].copy_from_slice(&w.to_le_bytes());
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

/// One dispatch of a [`Steps`].
struct Step<'m> {
    pipe: &'m wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    groups: u32,
    tag: &'static str,
    mark: Mark,
    /// A level 0's dispatch: the byte offset of its uniform slot, for [`Steps::settle`].
    seg: Option<u64>,
}

/// What [`submissions`] reads of a dispatch.
#[derive(Clone, Copy, Debug)]
struct Mark {
    /// Its share of a submission's budget, in `super::msm::Plan::seg_cost`'s units.
    cost: f64,
    unit: u32,
    job: u32,
    tail: bool,
}

/// [`Steps::submissions`] over the dispatches' marks.
fn submissions(marks: &[Mark], budget: Option<f64>) -> Vec<std::ops::Range<usize>> {
    let budget = budget.unwrap_or(f64::INFINITY);
    let mut out = Vec::new();
    let (mut start, mut cost) = (0, 0.0);
    // The current submission holds a tail whose level 0 began before it.
    let mut split_tail = false;
    let mut i = 0;
    while i < marks.len() {
        let Mark {
            unit, job, tail, ..
        } = marks[i];
        let end = i + marks[i..].iter().take_while(|m| m.unit == unit).count();
        let unit_cost: f64 = marks[i..end].iter().map(|m| m.cost).sum();
        if i > start && (cost + unit_cost > budget || (split_tail && !tail)) {
            out.push(start..i);
            (start, cost, split_tail) = (i, 0.0, false);
        }
        if tail && marks[..start].iter().any(|m| m.job == job) {
            split_tail = true;
        }
        cost += unit_cost;
        i = end;
    }
    out.push(start..marks.len());
    out
}

/// The word of a level 0's uniform (`SegP.i1`) whose top bits name the halves.
const SEG_I1: usize = 6;

/// For each dispatch, `Some(job)` if it is a level 0's: the bits [`Steps::settle`] gives it,
/// the half it writes in bit 31 and the half it reads in bit 30.
fn halves(segs: &[Option<u32>], subs: &[std::ops::Range<usize>]) -> Vec<Option<u32>> {
    let mut out = vec![None; segs.len()];
    for (s, sub) in subs.iter().enumerate() {
        let wr = s as u32 & 1;
        for i in sub.clone() {
            if let Some(job) = segs[i] {
                let follows = i > sub.start && segs[i - 1] == Some(job);
                let rd = if follows { wr } else { 1 - wr };
                out[i] = Some(wr << 31 | rd << 30);
            }
        }
    }
    out
}

/// A piece's work in the only shape a seal can vouch for: blits first, then **one**
/// compute pass a submission whose last dispatch is the seal's, then the copies out.
///
/// macOS aborts the compute pass that is running and nothing else in the command buffer
/// (`crate::readback::Seal`'s measurements), so a seal in a pass of its own passes over an
/// earlier pass that was cut short. Measured here before this existed: under load 30 on
/// this M2 Max, 1 in 12 to 1 in 30 `js_16x16_d32` MSM rounds came back wrong with no error,
/// in G1 and G2 alike, from submissions of three passes sealed in a fourth.
///
/// # Units, and where a piece may be cut
///
/// The dispatches are grouped in units ([`Self::unit`]); [`Self::submissions`] ends a
/// submission only between two of them. The clears and whatever is pushed before the first
/// unit (the sort) stay with the first submission. A unit is one dispatch of a level 0,
/// which runs a few entries of every slice, or a job's *tail*, the levels and reduction that fold those slots, each reading what the one
/// before it wrote. Every submission can be run again from its start, which is what a
/// retry does: no dispatch of a submission writes the unfinished sums its first level 0
/// dispatch reads ([`Self::settle`]), a tail never writes the slots it starts from, and a
/// submission that holds a tail without all of its job's level 0 ends before the next
/// job's level 0 writes them.
pub(crate) struct Steps<'m> {
    clears: Vec<(wgpu::Buffer, u64)>,
    steps: Vec<Step<'m>>,
    copies: Vec<(wgpu::Buffer, u64, u64, u64)>,
    tag: &'static str,
    unit: u32,
    job: u32,
    tail: bool,
}

impl<'m> Steps<'m> {
    pub fn new() -> Self {
        Self {
            clears: Vec::new(),
            steps: Vec::new(),
            copies: Vec::new(),
            tag: "",
            unit: 0,
            job: 0,
            tail: false,
        }
    }

    /// Names the dispatches pushed from here on, for [`Self::record_each`]'s times.
    pub fn tag(&mut self, tag: &'static str) {
        self.tag = tag;
    }

    /// Starts a job: a level 0 and its tail.
    pub fn job(&mut self) {
        self.job += 1;
    }

    /// Starts a unit of the job: its tail, or one dispatch of its level 0.
    pub fn unit(&mut self, tail: bool) {
        self.unit += 1;
        self.tail = tail;
    }

    /// Zero the first `bytes` of `buf` before the first submission's pass.
    pub fn clear(&mut self, buf: &wgpu::Buffer, bytes: u64) {
        self.clears.push((buf.clone(), bytes.next_multiple_of(4)));
    }

    pub fn push(
        &mut self,
        pipe: &'m wgpu::ComputePipeline,
        bg: wgpu::BindGroup,
        groups: u32,
        cost: f64,
    ) {
        self.push_step(pipe, bg, groups, cost, None);
    }

    /// [`Self::push`] for a dispatch of a level 0 whose uniform is slot `slot`.
    pub fn push_seg(
        &mut self,
        pipe: &'m wgpu::ComputePipeline,
        bg: wgpu::BindGroup,
        groups: u32,
        cost: f64,
        slot: u64,
    ) {
        self.push_step(pipe, bg, groups, cost, Some(slot));
    }

    fn push_step(
        &mut self,
        pipe: &'m wgpu::ComputePipeline,
        bg: wgpu::BindGroup,
        groups: u32,
        cost: f64,
        seg: Option<u64>,
    ) {
        self.steps.push(Step {
            pipe,
            bg,
            groups,
            tag: self.tag,
            mark: Mark {
                cost,
                unit: self.unit,
                job: self.job,
                tail: self.tail,
            },
            seg,
        });
    }

    /// Copy the first `bytes` of `src` to offset `dst_off` of the readback after the last
    /// submission's pass.
    pub fn copy(&mut self, src: &wgpu::Buffer, dst_off: u64, bytes: u64) {
        self.copy_at(src, 0, dst_off, bytes);
    }

    /// Copy `bytes` of `src` from `src_off` to offset `dst_off` of the readback after the
    /// last submission's pass.
    pub fn copy_at(&mut self, src: &wgpu::Buffer, src_off: u64, dst_off: u64, bytes: u64) {
        self.copies.push((src.clone(), src_off, dst_off, bytes));
    }

    /// The dispatches as submissions of at most `budget` each (one unit over it is a
    /// submission of its own), or one submission without a budget: ranges of dispatches.
    pub fn submissions(&self, budget: Option<f64>) -> Vec<std::ops::Range<usize>> {
        let marks: Vec<Mark> = self.steps.iter().map(|s| s.mark).collect();
        submissions(&marks, budget)
    }

    /// Tells every dispatch of a level 0 which half of the slices' sums it reads and which
    /// it writes, for the submissions `subs`: the dispatches of submission `s` write half
    /// `s & 1`, and one reads that half after another of its job in the same submission and
    /// the other half otherwise, where the submission before left it. So a submission run
    /// again from its start finds what its first dispatch reads as it was.
    pub fn settle(&self, subs: &[std::ops::Range<usize>], params: &mut Params) {
        let segs: Vec<Option<u32>> = self
            .steps
            .iter()
            .map(|s| s.seg.map(|_| s.mark.job))
            .collect();
        for (i, bits) in halves(&segs, subs).into_iter().enumerate() {
            if let (Some(slot), Some(bits)) = (self.steps[i].seg, bits) {
                params.or_word(slot, SEG_I1, bits);
            }
        }
    }

    /// One submission a dispatch, as [`Self::record_each`] runs them.
    pub fn each(&self) -> Vec<std::ops::Range<usize>> {
        (0..self.steps.len()).map(|i| i..i + 1).collect()
    }

    /// Encodes submission `range` of [`Self::submissions`] into `enc`, sealed by `rb`'s
    /// seal: the clears with the first, the copies out with the last.
    pub fn record(
        &self,
        device: &WgpuBackend,
        enc: &mut wgpu::CommandEncoder,
        rb: &crate::readback::Readback,
        range: std::ops::Range<usize>,
    ) -> Result<(), ProveError> {
        if range.start == 0 {
            for (b, bytes) in &self.clears {
                enc.clear_buffer(b, 0, Some(*bytes));
            }
        }
        let last = range.end == self.steps.len();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for s in &self.steps[range] {
                dispatch(&mut pass, s.pipe, &s.bg, s.groups);
            }
            rb.seal().dispatch(device, &mut pass);
        }
        if last {
            for (src, src_off, dst_off, bytes) in &self.copies {
                rb.copy_from_at(enc, src, *src_off, *dst_off, *bytes)?;
            }
        }
        Ok(())
    }

    /// [`Self::record`] of everything as one submission.
    pub fn record_all(
        &self,
        device: &WgpuBackend,
        enc: &mut wgpu::CommandEncoder,
        rb: &crate::readback::Readback,
    ) -> Result<(), ProveError> {
        self.record(device, enc, rb, 0..self.steps.len())
    }

    /// The same work with every dispatch a submission of its own, waited for, and the wall
    /// milliseconds of each run of one tag in order, with how many dispatches it was: the
    /// profile's split of a piece. The
    /// copies out are left in the encoder returned, sealed as [`Self::record`] seals. The
    /// caller writes the parameters first.
    pub async fn record_each(
        &self,
        device: &WgpuBackend,
        rb: &crate::readback::Readback,
    ) -> Result<(wgpu::CommandEncoder, Vec<(&'static str, u32, f64)>), ProveError> {
        let mut times: Vec<(&'static str, u32, f64)> = Vec::new();
        let mut enc = device.device().create_command_encoder(&Default::default());
        for (b, bytes) in &self.clears {
            enc.clear_buffer(b, 0, Some(*bytes));
        }
        for s in &self.steps {
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                dispatch(&mut pass, s.pipe, &s.bg, s.groups);
                rb.seal().dispatch(device, &mut pass);
            }
            let start = web_time::Instant::now();
            rb.submit_and_read(device, enc, 4).await?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            match times.last_mut() {
                Some((t, n, sum)) if *t == s.tag => {
                    *n += 1;
                    *sum += ms;
                }
                _ => times.push((s.tag, 1, ms)),
            }
            enc = device.device().create_command_encoder(&Default::default());
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            rb.seal().dispatch(device, &mut pass);
        }
        for (src, src_off, dst_off, bytes) in &self.copies {
            rb.copy_from_at(&mut enc, src, *src_off, *dst_off, *bytes)?;
        }
        Ok((enc, times))
    }

    /// The cost of dispatches `range`.
    pub fn cost(&self, range: std::ops::Range<usize>) -> f64 {
        self.steps[range].iter().map(|s| s.mark.cost).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A piece of `jobs` jobs after a sort: each `parts` level 0 dispatches of cost 1 and
    /// a tail of two dispatches, cost 1.
    fn piece(jobs: u32, parts: u32) -> Vec<Mark> {
        let mark = |cost, unit, job, tail| Mark {
            cost,
            unit,
            job,
            tail,
        };
        let mut m = vec![mark(0.1, 0, 0, false); 4];
        let mut unit = 0;
        for job in 1..=jobs {
            for _ in 0..parts {
                unit += 1;
                m.push(mark(1.0, unit, job, false));
            }
            unit += 1;
            m.push(mark(1.0, unit, job, true));
            m.push(mark(0.0, unit, job, true));
        }
        m
    }

    /// What a submission's first level 0 dispatch reads, a later dispatch of the same
    /// submission must not write: a retry runs the submission from its start. And a
    /// dispatch reads the half the one before it wrote.
    #[test]
    fn no_dispatch_writes_the_half_its_submission_starts_from() {
        let m = piece(3, 7);
        let segs: Vec<Option<u32>> = m
            .iter()
            .map(|x| (!x.tail && x.unit > 0).then_some(x.job))
            .collect();
        let each: Vec<std::ops::Range<usize>> = (0..m.len()).map(|i| i..i + 1).collect();
        let mut cuts: Vec<Vec<std::ops::Range<usize>>> = [0.5, 1.0, 2.5, 3.0, 4.5, 100.0]
            .iter()
            .map(|b| submissions(&m, Some(*b)))
            .collect();
        cuts.push(each);
        for subs in cuts {
            let bits = halves(&segs, &subs);
            let (wr, rd) = (
                |i: usize| bits[i].unwrap() >> 31,
                |i: usize| (bits[i].unwrap() >> 30) & 1,
            );
            for i in 0..m.len() {
                assert_eq!(bits[i].is_some(), segs[i].is_some());
                // A level 0's dispatch after another of its job reads what that one wrote.
                if i > 0 && segs[i].is_some() && segs[i] == segs[i - 1] {
                    assert_eq!(rd(i), wr(i - 1), "{subs:?} at {i}");
                }
            }
            for sub in &subs {
                let Some(first) = sub.clone().find(|&i| segs[i].is_some()) else {
                    continue;
                };
                if first == sub.start {
                    for i in sub.clone().filter(|&i| segs[i].is_some()) {
                        assert_ne!(wr(i), rd(first), "{subs:?}: {i} writes what {first} reads");
                    }
                }
            }
        }
    }

    #[test]
    fn a_piece_without_a_budget_is_one_submission() {
        let m = piece(3, 4);
        assert_eq!(submissions(&m, None), vec![0..m.len()]);
        assert_eq!(submissions(&[], None), vec![0..0]);
    }

    #[test]
    fn submissions_end_between_units_and_hold_the_budget() {
        let m = piece(3, 4);
        for budget in [0.5, 1.0, 2.5, 3.0, 7.0, 100.0] {
            let subs = submissions(&m, Some(budget));
            assert_eq!(subs[0].start, 0);
            assert_eq!(subs.last().unwrap().end, m.len());
            for w in subs.windows(2) {
                assert_eq!(w[0].end, w[1].start);
                // Never inside a unit: a tail's dispatches stay together.
                assert_ne!(m[w[0].end - 1].unit, m[w[1].start].unit, "{budget}");
            }
            for r in &subs {
                let cost: f64 = m[r.clone()].iter().map(|x| x.cost).sum();
                let units = m[r.clone()]
                    .iter()
                    .map(|x| x.unit)
                    .collect::<std::collections::BTreeSet<_>>();
                assert!(cost <= budget + 1e-9 || units.len() <= 2, "{budget} {r:?}");
            }
        }
        assert_eq!(submissions(&m, Some(100.0)).len(), 1);
    }

    /// A tail whose level 0 began in an earlier submission reads slots that the next job's
    /// level 0 writes, so that level 0 must not share its submission: a retry runs the
    /// submission from its start.
    #[test]
    fn no_level_0_follows_a_split_tail_in_one_submission() {
        let m = piece(4, 3);
        for budget in [1.0, 2.0, 2.5, 3.5, 4.5, 6.0] {
            for r in submissions(&m, Some(budget)) {
                let sub = &m[r.clone()];
                for (i, x) in sub.iter().enumerate() {
                    let split = x.tail && m[..r.start].iter().any(|y| y.job == x.job);
                    if split {
                        assert!(
                            sub[i..].iter().all(|y| y.tail),
                            "budget {budget}: {r:?} runs a level 0 after a split tail"
                        );
                    }
                }
            }
        }
        // The sort's dispatches stay together, in the first submission with the clears.
        assert_eq!(submissions(&m, Some(0.01))[0], 0..4);
    }
}
