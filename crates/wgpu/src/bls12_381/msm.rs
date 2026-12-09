//! Stages 5 to 9 on the device: base sets cut under the storage binding limit, the window
//! planner, the scratch every MSM reuses, and the encoding of one sort group's piece.
//!
//! # The shape of one MSM, and what each piece costs
//!
//! A *piece* is a range of bases that fits in one base buffer. Its scalars go through one
//! counting sort ([`super::gen`]'s `count`, `scan_blocks`, `scan_top`, `scatter`), and
//! every job that shares those scalars (A and B-in-G1 share the witness) runs the point
//! half over the same sorted entries: `seg0`, a few `segp` levels until the buckets are
//! whole, `reduce`, and a few more `segp` levels until each window is one point. The host
//! reads one point per window and runs Horner.
//!
//! # The planner, re-derived for this curve
//!
//! Cost in mixed additions: every nonzero digit is one, and every bucket is two full
//! additions in the reduction (`S += B_k`, `T += S`), each priced at [`ADD_PER_MADD`]
//! mixed ones. So `cost(c) = E(c) (1 + SORT_PER_ENTRY) + 2 ADD_PER_MADD W(c) 2^(c-1)`,
//! where `E(c)` is an upper bound on the nonzero digits the host computes from each
//! scalar's bit length ([`ScalarBits`]): a witness of bits costs one entry a scalar at any
//! window, so its MSMs take a small `c`, and `H`'s full-width scalars a large one. The
//! bound is also what the dispatches and the slot buffers are sized by, which is why it has
//! to be tight. BLS12-381 scalars are 255 bits and the windows are laid over 256, so
//! `W(c) = ceil(256 / c)` and the top window never borrows.
//!
//! # Constant work
//!
//! Under [`Work::Constant`] the planner counts every scalar as 255 bits whatever its value
//! ([`ScalarBits::constant`]), so `c`, the entries, the slices and every level follow the
//! key; every scalar has an entry in every window, a zero digit (a zero scalar's every
//! digit) going to its window's dummy bucket ([`Plan::dummy`]) as one mixed addition of
//! its base; every `segp` slot and every bucket in the reduction costs its addition, an
//! empty one's dropped or the identity. What still follows the scalars: the sort's atomics,
//! where each entry lands and so which runs a slice holds and what it stores, and the
//! identity and doubling tails inside each addition.

use std::ops::Range;

use snarkrs_field::bls12_381::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use snarkrs_field::{BigInteger, PrimeField};
use snarkrs_gpu_layout::as_bytes;
use snarkrs_gpu_layout::bls12_381::emit::Group;
use snarkrs_gpu_layout::bls12_381::{
    PackedFq, PackedFq2, PackedG1Affine, PackedG1Xyzz, PackedG2Affine, PackedG2Xyzz,
};
use snarkrs_groth16::ProveError;
use wgpu::util::DeviceExt as _;

use super::gen::{self, bind, entry, SCAN_BLOCK, WG};
use super::pipes::{head, uniform, whole, Module, Params, Steps};
use crate::device::{bad, WgpuBackend};
pub use crate::msm::Work;

/// Bits the signed windows are laid over: BLS12-381's `r < 2^255`, plus one.
pub const RECODE_BITS: u32 = 256;
/// Smallest and largest window the planner considers.
pub const C_MIN: u32 = 4;
pub const C_MAX_G1: u32 = 16;
pub const C_MAX_G2: u32 = 15;
/// A full XYZZ addition in mixed additions, both microcoded through the same VM: 23 `Fq`
/// products against 17 for G1 (`emit`'s table header), so about 1.35.
pub const ADD_PER_MADD: f64 = 1.35;
/// The sort's count and scatter per entry, against one mixed addition.
pub const SORT_PER_ENTRY: f64 = 0.05;

/// The work one browser submission may hold, in mixed G1 additions by [`Plan::cost`]: about
/// 80 ms of Chrome on an M2 Max, which ran 19 to 22 ns a G1 addition and 6 times that a G2
/// one ([`G2_PER_G1`]) on js_8x8_d32 and js_16x16_d32. Chrome's Metal kills a command
/// buffer that holds the GPU from the compositor too long, as macOS does natively, but
/// Dawn reports it as an internal error and the device is lost, so there is no retry to
/// fall back on. js_16x16_d32 in a visible tab, runs of 15 proofs on a fresh page: unsplit
/// (one 385 ms B-in-G2 submission) died on the first or second proof; at 8 M (145-175 ms)
/// 5 of 8 runs died, in a B-in-G2 submission; at 4 M none of 11 (165 proofs), for
/// about 10% more proving time than 8 M.
pub const SUBMIT_MADDS: f64 = 4.0e6;
/// [`SUBMIT_MADDS`] on iOS, which loses the device to long submissions well before macOS
/// does: Safari on an iPhone 17 Pro (iOS 26.3) lost it on js_16x16_d32 at 4 M, after three
/// B-in-G2 submissions of 1.4 s each, and proved at 1 M (9.7 s a proof). The Mac pays for
/// the smaller cut (Safari js_8x8_d32 463-475 ms at 4 M, 703-764 at 1 M), so only iOS takes it.
pub const SUBMIT_MADDS_IOS: f64 = 1.0e6;
/// A G2 mixed addition against a G1 one, in Chrome's measured time.
pub const G2_PER_G1: f64 = 6.0;

/// Windows of `c` bits over [`RECODE_BITS`].
pub fn windows(c: u32) -> u32 {
    RECODE_BITS.div_ceil(c)
}

/// Bytes of one affine base / one XYZZ point.
pub fn aff_bytes(g: Group) -> u64 {
    match g {
        Group::G1 => 96,
        Group::G2 => 192,
    }
}
pub fn pt_bytes(g: Group) -> u64 {
    2 * aff_bytes(g)
}

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

/// Target threads for `seg0`: the slice length is the entries over this, at least
/// [`L0_MIN`]. `G16_BLS_SEG_THREADS` overrides.
pub const SEG_THREADS: u32 = 32_768;
pub const L0_MIN: u32 = 8;
/// Slots one `segp` thread folds. `G16_BLS_SEGP_LEN` overrides.
///
/// The upper levels run a few hundred threads, so they cost serial VM latency and not
/// throughput: under the bench lock at load 11 to 23, js_2x2_d16 median 58 to 59 ms at 8
/// against 67 to 75 at 16 and 108 at 64, js_16x16_d32 430 to 438 against 477 to 487. 4 to 6
/// were within the noise of 8.
pub const LP: u32 = 8;
/// Target threads for `reduce`. `G16_BLS_RED_THREADS` overrides.
pub const RED_THREADS: u32 = 8_192;

/// Nonzero digits a scalar of `bits` bits has at most, at window `c`.
pub fn digits_bound(bits: u32, c: u32) -> u32 {
    if bits == 0 {
        return 0;
    }
    (bits.div_ceil(c) + u32::from(bits.is_multiple_of(c))).min(windows(c))
}

/// Bit lengths of a job's scalars, for the planner: the first `full` are `H`'s and counted
/// as 255 bits; the rest are `bits[off..]`, the witness's.
#[derive(Clone, Copy)]
pub struct ScalarBits<'a> {
    pub full: usize,
    pub bits: &'a [u8],
    pub off: usize,
}

impl ScalarBits<'static> {
    /// Every scalar counted as 255 bits, H's or not: [`Work::Constant`]'s planner input,
    /// which reads no scalar.
    pub fn constant() -> Self {
        Self {
            full: usize::MAX,
            bits: &[],
            off: 0,
        }
    }
}

impl ScalarBits<'_> {
    /// The bit length of scalar `i`.
    pub fn at(&self, i: usize) -> u32 {
        if i < self.full {
            255
        } else {
            u32::from(self.bits[self.off + i - self.full])
        }
    }

    /// How many scalars in `range` have each bit length.
    pub fn histogram(&self, range: Range<usize>) -> [u64; 256] {
        let mut h = [0u64; 256];
        let split = range.end.min(self.full).max(range.start);
        h[255] += (split - range.start) as u64;
        for i in split..range.end {
            h[self.bits[self.off + i - self.full] as usize] += 1;
        }
        h
    }
}

/// The bit length of every witness entry, in standard form.
pub fn witness_bits(w: &[Fr]) -> Vec<u8> {
    fn one(x: &Fr) -> u8 {
        x.into_bigint().num_bits() as u8
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        w.par_iter().map(one).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        w.iter().map(one).collect()
    }
}

/// `range` cut into `parts` ranges of about equal digits at window `c`, none empty: the
/// submissions a piece too big for one is run as. Each is an MSM of its own, so the sum of
/// their results is the piece's, exactly.
pub fn cut(bits: &ScalarBits, range: Range<usize>, c: u32, parts: usize) -> Vec<Range<usize>> {
    let weight = |i: usize| u64::from(digits_bound(bits.at(i), c)) + 1;
    let total: u64 = range.clone().map(weight).sum();
    let parts = parts.clamp(1, range.len().max(1));
    let mut out = Vec::with_capacity(parts);
    let (mut start, mut acc) = (range.start, 0u64);
    for i in range.clone() {
        acc += weight(i);
        let k = out.len() as u64 + 1;
        if out.len() + 1 < parts && acc * parts as u64 >= total * k {
            out.push(start..i + 1);
            start = i + 1;
        }
    }
    if start < range.end || out.is_empty() {
        out.push(start..range.end);
    }
    out
}

/// One `segp` level: `m` input slots, `l` a slice, `slices` threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub m: u32,
    pub l: u32,
    pub slices: u32,
}

/// Levels folding `m` keyed slots until one slice holds them all.
pub fn levels(mut m: u32, lp: u32) -> Vec<Level> {
    let mut out = Vec::new();
    loop {
        let l = if m <= 2 * lp { m.max(1) } else { lp };
        let slices = m.div_ceil(l).max(1);
        out.push(Level { m, l, slices });
        if slices == 1 {
            return out;
        }
        m = 2 * slices;
    }
}

/// Everything about one piece that is decided on the host.
#[derive(Clone, Debug)]
pub struct Plan {
    pub c: u32,
    pub nw: u32,
    pub nb: u32,
    /// Bound on the entries the sort writes.
    pub e: u32,
    pub l0: u32,
    pub slices0: u32,
    pub bucket_levels: Vec<Level>,
    pub groups: u32,
    pub range: u32,
    pub window_levels: Vec<Level>,
    /// [`Work::Constant`]: one dummy bucket a window after the `nw nb` real ones, keyed
    /// `nw nb + w`, which takes the window's zero digits and which no reduction reads.
    pub dummy: bool,
}

impl Plan {
    /// The planner's cost for `jobs` jobs over one sort, in mixed G1 additions.
    pub fn cost(&self, g: Group, jobs: usize) -> f64 {
        let per = match g {
            Group::G1 => 1.0,
            Group::G2 => G2_PER_G1,
        };
        let one = f64::from(self.e) * (1.0 + SORT_PER_ENTRY)
            + 2.0 * ADD_PER_MADD * f64::from(self.nw) * f64::from(self.nb);
        per * one * jobs as f64
    }

    /// Bucket keys, the dummy ones included.
    pub fn keys(&self) -> u32 {
        self.nw * self.nb + if self.dummy { self.nw } else { 0 }
    }
    /// Slots the bigger of the two spill buffers must hold.
    pub fn slot_cap(&self) -> u32 {
        let mut cap = (2 * self.slices0).max(self.nw * self.groups);
        for l in self.bucket_levels.iter().chain(&self.window_levels) {
            cap = cap.max(2 * l.slices).max(l.m);
        }
        cap
    }

    /// The cheapest window for a piece of `hist`, under `max_c` and the binding limit;
    /// under [`Work::Constant`] `hist` must be [`ScalarBits::constant`]'s, every scalar an
    /// entry in every window.
    pub fn choose_with(
        hist: &[u64; 256],
        g: Group,
        limit: u64,
        work: Work,
    ) -> Result<Self, ProveError> {
        let mut plan = Self::choose(hist, g, limit)?;
        if work == Work::Constant {
            let len: u64 = hist.iter().sum();
            if hist[255] != len || u64::from(plan.e) != len * u64::from(plan.nw) {
                return Err(bad(
                    "a constant-work plan counts every scalar in every window",
                ));
            }
            plan.dummy = true;
        }
        Ok(plan)
    }

    /// The cheapest window for a piece of `hist`, under `max_c` and the binding limit.
    pub fn choose(hist: &[u64; 256], g: Group, limit: u64) -> Result<Self, ProveError> {
        let max_c = match g {
            Group::G1 => C_MAX_G1,
            Group::G2 => C_MAX_G2,
        };
        let forced = env_u32("G16_BLS_C");
        let mut best: Option<(f64, u32, u64)> = None;
        for c in C_MIN..=max_c {
            if forced.is_some_and(|f| f != c) {
                continue;
            }
            let nw = windows(c);
            let nb = 1u64 << (c - 1);
            let e: u64 = (1..256)
                .map(|b| hist[b] * u64::from(digits_bound(b as u32, c)))
                .sum();
            // `nb + 1`: room for a constant-work plan's dummy bucket.
            if e * 4 > limit || u64::from(nw) * (nb + 1) * pt_bytes(g) > limit || e >= 1 << 31 {
                continue;
            }
            let cost =
                e as f64 * (1.0 + SORT_PER_ENTRY) + 2.0 * ADD_PER_MADD * (nw as f64) * nb as f64;
            if best.is_none_or(|(b, _, _)| cost < b) {
                best = Some((cost, c, e));
            }
        }
        let (_, c, e) = best.ok_or_else(|| {
            bad(format!(
                "no window fits a piece under the {limit}-byte storage binding limit{}",
                if forced.is_some() {
                    " at G16_BLS_C"
                } else {
                    ""
                }
            ))
        })?;
        Ok(Self::with(c, e as u32))
    }

    /// The plan at window `c` for at most `e` entries.
    pub fn with(c: u32, e: u32) -> Self {
        let nw = windows(c);
        let nb = 1u32 << (c - 1);
        let t0 = env_u32("G16_BLS_SEG_THREADS").unwrap_or(SEG_THREADS).max(1);
        let lp = env_u32("G16_BLS_SEGP_LEN").unwrap_or(LP).max(3);
        let red = env_u32("G16_BLS_RED_THREADS").unwrap_or(RED_THREADS).max(1);
        let l0 = e.div_ceil(t0).max(L0_MIN);
        let slices0 = e.div_ceil(l0).max(1);
        let bucket_levels = if slices0 > 1 {
            levels(2 * slices0, lp)
        } else {
            Vec::new()
        };
        let groups = (red / nw).clamp(1, (nb / 4).max(1));
        let range = nb.div_ceil(groups);
        let groups = nb.div_ceil(range);
        let window_levels = levels(nw * groups, lp);
        Self {
            c,
            nw,
            nb,
            e,
            l0,
            slices0,
            bucket_levels,
            groups,
            range,
            window_levels,
            dummy: false,
        }
    }
}

/// One buffer of bases, `len` of them from index `start` of the set.
pub struct BaseChunk {
    pub buf: wgpu::Buffer,
    pub start: usize,
    pub len: usize,
}

/// A query's bases on the device, cut into buffers under the storage binding limit.
pub struct BaseSet {
    pub group: Group,
    pub chunks: Vec<BaseChunk>,
    pub len: usize,
}

impl BaseSet {
    /// Most bases one buffer holds for `g` on `device` (`G16_BLS_CHUNK` lowers it).
    pub fn chunk_cap(device: &WgpuBackend, g: Group) -> usize {
        let l = device.granted_limits();
        let limit = l.max_storage_buffer_binding_size.min(l.max_buffer_size);
        let cap = (limit / aff_bytes(g)) as usize;
        match env_u32("G16_BLS_CHUNK") {
            Some(c) if c > 0 => cap.min(c as usize),
            _ => cap,
        }
    }

    fn upload<T, P: snarkrs_gpu_layout::Packed + Default>(
        device: &WgpuBackend,
        label: &str,
        g: Group,
        parts: &[&[T]],
        pack: impl Fn(&[T], &mut [P]),
    ) -> Self {
        let len: usize = parts.iter().map(|p| p.len()).sum();
        let cap = Self::chunk_cap(device, g).max(1);
        let mut chunks = Vec::new();
        let mut start = 0;
        loop {
            let n = cap.min(len - start);
            // An empty set still gets one buffer, so every job has something to bind.
            let mut packed = vec![P::default(); n.max(1)];
            let (mut at, mut skip) = (0, start);
            for p in parts {
                if skip >= p.len() {
                    skip -= p.len();
                    continue;
                }
                let take = (p.len() - skip).min(n - at);
                pack(&p[skip..skip + take], &mut packed[at..at + take]);
                at += take;
                skip = 0;
                if at == n {
                    break;
                }
            }
            let buf = device
                .device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: as_bytes(&packed),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            chunks.push(BaseChunk { buf, start, len: n });
            start += n;
            if start >= len {
                break;
            }
        }
        Self {
            group: g,
            chunks,
            len,
        }
    }

    pub fn g1(device: &WgpuBackend, label: &str, parts: &[&[G1Affine]]) -> Self {
        Self::upload(device, label, Group::G1, parts, PackedG1Affine::pack_into)
    }

    pub fn g2(device: &WgpuBackend, label: &str, parts: &[&[G2Affine]]) -> Self {
        Self::upload(device, label, Group::G2, parts, PackedG2Affine::pack_into)
    }

    pub fn bytes(&self) -> u64 {
        self.len as u64 * aff_bytes(self.group)
    }

    /// `range` cut at this set's chunk edges: `(chunk, local range in the chunk)`.
    pub fn pieces(&self, range: Range<usize>) -> Vec<(usize, Range<usize>)> {
        let mut out = Vec::new();
        for (i, ch) in self.chunks.iter().enumerate() {
            let lo = range.start.max(ch.start);
            let hi = range.end.min(ch.start + ch.len);
            if lo < hi {
                out.push((i, lo - ch.start..hi - ch.start));
            }
        }
        out
    }
}

/// Where a job's scalars are: scalar `g` is `sa[g]` below `n1`, `sb[sb_off + g - n1]` from
/// there, both standard form.
#[derive(Clone, Copy)]
pub struct Scalars<'a> {
    pub sa: &'a wgpu::Buffer,
    pub sb: &'a wgpu::Buffer,
    pub n1: u32,
    pub sb_off: u32,
}

/// A storage buffer that grows to the largest size asked of it.
#[derive(Default)]
pub(crate) struct Grow {
    buf: Option<wgpu::Buffer>,
}

impl Grow {
    pub fn get(&mut self, device: &WgpuBackend, label: &str, bytes: u64) -> &wgpu::Buffer {
        let bytes = bytes.max(256).next_multiple_of(256);
        if self.buf.as_ref().is_none_or(|b| b.size() < bytes) {
            self.buf = Some(device.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        self.buf.as_ref().unwrap()
    }
}

/// Everything one MSM piece writes, reused by every piece of every proof on a circuit.
#[derive(Default)]
pub(crate) struct Scratch {
    cnt: Grow,
    fill: Grow,
    off: Grow,
    blk: Grow,
    tot: Grow,
    keys: Grow,
    ent: Grow,
    sk: [Grow; 2],
    sp: [Grow; 2],
    buckets: Grow,
    wsum: [Grow; 3],
}

/// One job of a piece: its bases and where its window sums go in the readback.
pub(crate) struct PieceJob<'a> {
    pub module: &'a Module,
    pub group: Group,
    pub bases: &'a wgpu::Buffer,
    pub coff: u32,
    pub rb_off: u64,
}

/// Bytes of a piece job's readback: one point per window.
pub fn readback_bytes(plan: &Plan, g: Group) -> u64 {
    u64::from(plan.nw) * pt_bytes(g)
}

/// Encodes the sort for scalars `start .. start + len` of `src`, then every job over it,
/// copying each job's window sums into `staging` at its `rb_off`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_piece<'m>(
    device: &WgpuBackend,
    int: &'m Module,
    s: &mut Scratch,
    params: &mut Params,
    pbuf: &wgpu::Buffer,
    out: &mut Steps<'m>,
    src: Scalars<'_>,
    start: u32,
    len: u32,
    plan: &Plan,
    jobs: &[PieceJob<'m>],
) -> Result<(), ProveError> {
    if jobs.len() > s.wsum.len() {
        return Err(bad(
            "more jobs share a sort than there are window-sum buffers",
        ));
    }
    let k = plan.keys();
    let kb = u64::from(k) * 4;
    let nblk = k.div_ceil(SCAN_BLOCK);
    let e = u64::from(plan.e.max(1));
    let cnt = s.cnt.get(device, "bls cnt", kb).clone();
    let fill = s.fill.get(device, "bls fill", kb).clone();
    let off = s.off.get(device, "bls off", kb).clone();
    let blk = s.blk.get(device, "bls blk", u64::from(nblk) * 4).clone();
    let tot = s.tot.get(device, "bls tot", 4).clone();
    let keys = s.keys.get(device, "bls keys", e * 4).clone();
    let ent = s.ent.get(device, "bls ent", e * 4).clone();
    out.clear(&cnt, kb);
    out.clear(&fill, kb);

    let cw = u32::from(plan.dummy);
    let dig = params.push([len, start, src.n1, src.sb_off, plan.c, plan.nw, plan.nb, cw])?;
    let scan = params.push([k, nblk, 0, 0, 0, 0, 0, 0])?;
    let bg_count = int.bind(
        device,
        entry::COUNT,
        &[
            (bind::D_SA, whole(src.sa)),
            (bind::D_SB, whole(src.sb)),
            (bind::D_CNT, head(&cnt, kb)),
            (bind::D_P, uniform(pbuf, dig)),
        ],
    )?;
    let bg_blocks = int.bind(
        device,
        entry::SCAN_BLOCKS,
        &[
            (bind::S_CNT, head(&cnt, kb)),
            (bind::S_OFF, head(&off, kb)),
            (bind::S_BLK, head(&blk, u64::from(nblk) * 4)),
            (bind::S_P, uniform(pbuf, scan)),
        ],
    )?;
    let bg_top = int.bind(
        device,
        entry::SCAN_TOP,
        &[
            (bind::S_BLK, head(&blk, u64::from(nblk) * 4)),
            (bind::S_TOT, head(&tot, 4)),
            (bind::S_P, uniform(pbuf, scan)),
        ],
    )?;
    let bg_scatter = int.bind(
        device,
        entry::SCATTER,
        &[
            (bind::D_SA, whole(src.sa)),
            (bind::D_SB, whole(src.sb)),
            (bind::X_OFF, head(&off, kb)),
            (bind::X_BLK, head(&blk, u64::from(nblk) * 4)),
            (bind::X_FILL, head(&fill, kb)),
            (bind::X_KEYS, head(&keys, e * 4)),
            (bind::X_ENT, head(&ent, e * 4)),
            (bind::D_P, uniform(pbuf, dig)),
        ],
    )?;
    out.push(int.pipeline(entry::COUNT)?, bg_count, len.div_ceil(WG));
    out.push(int.pipeline(entry::SCAN_BLOCKS)?, bg_blocks, nblk);
    out.push(int.pipeline(entry::SCAN_TOP)?, bg_top, 1);
    out.push(int.pipeline(entry::SCATTER)?, bg_scatter, len.div_ceil(WG));

    for (ji, job) in jobs.iter().enumerate() {
        let g = job.group;
        let ptb = pt_bytes(g);
        let cap = u64::from(plan.slot_cap().max(1));
        let sk = [
            s.sk[0].get(device, "bls slot keys 0", cap * 4).clone(),
            s.sk[1].get(device, "bls slot keys 1", cap * 4).clone(),
        ];
        let sp = [
            s.sp[0].get(device, "bls slot points 0", cap * ptb).clone(),
            s.sp[1].get(device, "bls slot points 1", cap * ptb).clone(),
        ];
        let buckets = s
            .buckets
            .get(device, "bls buckets", u64::from(k) * ptb)
            .clone();
        let wsum = s.wsum[ji]
            .get(device, "bls window sums", u64::from(plan.nw) * ptb)
            .clone();
        let seg0 = gen::point_entry(g, "seg0");
        let segp = gen::point_entry(g, "segp");
        let reduce = gen::point_entry(g, "reduce");
        let m = job.module;

        let mut binds: Vec<(String, wgpu::BindGroup, u32)> = Vec::new();
        let p0 = params.push([plan.l0, plan.e, plan.slices0, job.coff, 0, 0, 0, 0])?;
        binds.push((
            seg0.clone(),
            m.bind(
                device,
                &seg0,
                &[
                    (bind::KEYS, head(&keys, e * 4)),
                    (bind::ENT, head(&ent, e * 4)),
                    (bind::BASES, whole(job.bases)),
                    (bind::TOT, head(&tot, 4)),
                    (bind::OUT, head(&buckets, u64::from(k) * ptb)),
                    (bind::SKEYS, head(&sk[0], u64::from(2 * plan.slices0) * 4)),
                    (bind::SPTS, head(&sp[0], u64::from(2 * plan.slices0) * ptb)),
                    (bind::SP, uniform(pbuf, p0)),
                ],
            )?,
            plan.slices0.div_ceil(WG),
        ));
        // Spill levels into the buckets, then the reduction, then levels into the window sums.
        let mut cur = 0usize;
        let level = |params: &mut Params,
                     cur: &mut usize,
                     lv: &Level,
                     out: &wgpu::Buffer,
                     out_bytes: u64|
         -> Result<(String, wgpu::BindGroup, u32), ProveError> {
            let p = params.push([lv.l, lv.m, lv.slices, 0, cw, 0, 0, 0])?;
            let (i, o) = (*cur, 1 - *cur);
            let bg = m.bind(
                device,
                &segp,
                &[
                    (bind::PKEYS, head(&sk[i], u64::from(lv.m) * 4)),
                    (bind::PPTS, head(&sp[i], u64::from(lv.m) * ptb)),
                    (bind::OUT, head(out, out_bytes)),
                    (bind::SKEYS, head(&sk[o], u64::from(2 * lv.slices) * 4)),
                    (bind::SPTS, head(&sp[o], u64::from(2 * lv.slices) * ptb)),
                    (bind::SP, uniform(pbuf, p)),
                ],
            )?;
            *cur = o;
            Ok((segp.clone(), bg, lv.slices.div_ceil(WG)))
        };
        for lv in &plan.bucket_levels {
            binds.push(level(params, &mut cur, lv, &buckets, u64::from(k) * ptb)?);
        }
        let pr = params.push([plan.nb, plan.groups, plan.range, plan.nw, cw, 0, 0, 0])?;
        let red_slots = u64::from(plan.nw * plan.groups);
        binds.push((
            reduce.clone(),
            m.bind(
                device,
                &reduce,
                &[
                    (bind::BK, head(&buckets, u64::from(k) * ptb)),
                    (bind::CNTR, head(&cnt, kb)),
                    (bind::SKEYS, head(&sk[0], red_slots * 4)),
                    (bind::SPTS, head(&sp[0], red_slots * ptb)),
                    (bind::RP, uniform(pbuf, pr)),
                ],
            )?,
            (plan.nw * plan.groups).div_ceil(WG),
        ));
        cur = 0;
        let wbytes = u64::from(plan.nw) * ptb;
        for lv in &plan.window_levels {
            binds.push(level(params, &mut cur, lv, &wsum, wbytes)?);
        }
        for (name, bg, groups) in binds {
            out.push(m.pipeline(&name)?, bg, groups);
        }
        out.copy(&wsum, job.rb_off, wbytes);
    }
    Ok(())
}

fn fq(w: &[u32]) -> PackedFq {
    let mut v = [0u32; 12];
    v.copy_from_slice(&w[..12]);
    PackedFq { v }
}

fn fq2(w: &[u32]) -> PackedFq2 {
    PackedFq2 {
        c0: fq(&w[..12]),
        c1: fq(&w[12..24]),
    }
}

/// `sum_w 2^(c w) S_w` over the window sums in `bytes`, G1.
pub fn horner_g1(bytes: &[u8], c: u32) -> G1Projective {
    let words: &[u32] = bytemuck::cast_slice(bytes);
    let pts: Vec<G1Projective> = words
        .as_chunks::<48>()
        .0
        .iter()
        .map(|w| {
            PackedG1Xyzz {
                x: fq(&w[0..]),
                y: fq(&w[12..]),
                zz: fq(&w[24..]),
                zzz: fq(&w[36..]),
            }
            .to_projective()
        })
        .collect();
    horner(&pts, c)
}

/// The same for G2.
pub fn horner_g2(bytes: &[u8], c: u32) -> G2Projective {
    let words: &[u32] = bytemuck::cast_slice(bytes);
    let pts: Vec<G2Projective> = words
        .as_chunks::<96>()
        .0
        .iter()
        .map(|w| {
            PackedG2Xyzz {
                x: fq2(&w[0..]),
                y: fq2(&w[24..]),
                zz: fq2(&w[48..]),
                zzz: fq2(&w[72..]),
            }
            .to_projective()
        })
        .collect();
    horner(&pts, c)
}

fn horner<P: snarkrs_field::CurveGroup>(pts: &[P], c: u32) -> P {
    let mut acc = P::zero();
    for p in pts.iter().rev() {
        for _ in 0..c {
            acc.double_in_place();
        }
        acc += p;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_covers_the_range_in_equal_digit_parts() {
        let bits: Vec<u8> = (0..1000)
            .map(|i| if i % 10 == 0 { 254 } else { 1 })
            .collect();
        let sb = ScalarBits {
            full: 100,
            bits: &bits,
            off: 0,
        };
        for parts in [1, 2, 3, 7, 1100] {
            let r = cut(&sb, 50..1000, 13, parts);
            assert!(r.len() <= parts, "{parts}");
            if parts <= 7 {
                assert_eq!(r.len(), parts);
            }
            assert_eq!(r[0].start, 50);
            assert_eq!(r.last().unwrap().end, 1000);
            for w in r.windows(2) {
                assert_eq!(w[0].end, w[1].start);
            }
            assert!(r.iter().all(|x| !x.is_empty()));
        }
        // The full-width head weighs more, so the first of two parts is the shorter.
        let r = cut(&sb, 0..1000, 13, 2);
        assert!(r[0].len() < r[1].len(), "{r:?}");
        assert_eq!(cut(&sb, 7..8, 13, 4), vec![7..8]);
    }

    #[test]
    fn digit_bound_counts_the_carry_window() {
        // bits = c: one window holds bits [0, c), and its top bit set makes window 1 +1.
        assert_eq!(digits_bound(8, 8), 2);
        assert_eq!(digits_bound(7, 8), 1);
        assert_eq!(digits_bound(1, 8), 1);
        assert_eq!(digits_bound(0, 8), 0);
        assert_eq!(digits_bound(255, 16), 16);
        assert_eq!(digits_bound(255, 15), 18);
        for c in C_MIN..=C_MAX_G1 {
            assert!(windows(c) * c >= 256 && (windows(c) - 1) * c < 256);
        }
    }

    #[test]
    fn levels_end_in_one_slice_and_shrink() {
        for m in [1u32, 2, 31, 32, 33, 1000, 65_536, 1 << 20] {
            let ls = levels(m, 16);
            assert_eq!(ls.last().unwrap().slices, 1, "{m}");
            for w in ls.windows(2) {
                assert!(w[1].m < w[0].m);
                assert_eq!(w[1].m, 2 * w[0].slices);
            }
        }
    }

    #[test]
    fn the_planner_takes_small_windows_for_bits_and_large_for_h() {
        let mut bits = [0u64; 256];
        bits[1] = 140_000;
        let p = Plan::choose(&bits, Group::G1, 128 << 20).unwrap();
        assert!(p.c <= 8, "{p:?}");
        let mut full = [0u64; 256];
        full[255] = 1 << 18;
        let p = Plan::choose(&full, Group::G1, 128 << 20).unwrap();
        assert!((12..=16).contains(&p.c), "{p:?}");
    }

    /// A constant-work plan reads no scalar: every one an entry in every window, and one
    /// dummy bucket a window behind the real ones.
    #[test]
    fn a_constant_work_plan_follows_the_length_alone() {
        let k = ScalarBits::constant();
        for g in [Group::G1, Group::G2] {
            for len in [1usize, 7, 1000, 1 << 18] {
                let p =
                    Plan::choose_with(&k.histogram(0..len), g, 128 << 20, Work::Constant).unwrap();
                assert!(p.dummy);
                assert_eq!(p.e as usize, len * p.nw as usize, "{p:?}");
                assert_eq!(p.keys(), p.nw * (p.nb + 1));
            }
        }
        let mut bits = [0u64; 256];
        bits[1] = 1000;
        assert!(Plan::choose_with(&bits, Group::G1, 128 << 20, Work::Constant).is_err());
    }
}
