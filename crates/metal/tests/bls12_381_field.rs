//! The emitted BLS12-381 MSL, run on this Mac's GPU and checked bit for bit against the CPU.
//!
//! The source is `snarkrs_gpu_layout::bls12_381::emit::probe::module(Msl, ..)`, compiled
//! through `newLibraryWithSource`, in both point spellings. Every probe runs the shared
//! oracle's cases (`probe::cases`: edge limb patterns, doubling and cancelling point pairs,
//! identities, `(0, 0)` bases, then random), so a pass means the Metal compiler computed what
//! the CPU raw layer computes, XYZZ limbs included.
//!
//! `bls12_381_throughput` (ignored) times the dependent-chain bench kernels beside the same
//! chain over BN254's `fq_mul`, `fq2_mul` and G1/G2 `pt_madd` from `msm.metal`, for the MSM
//! planners' calibration. Run it alone, under the machine's bench lock.

#![cfg(target_os = "macos")]

use std::ptr::NonNull;
use std::time::Instant;

use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLResourceOptions,
};
use snarkrs_gpu_layout::bls12_381::emit::probe::{cases, module, Ty, BENCHES, PROBES};
use snarkrs_gpu_layout::bls12_381::emit::{Dialect, Options, PointStyle};
use snarkrs_metal::kernels::{FR_MSL, MSM_MSL};
use snarkrs_metal::mtl::{self, Buffer, ComputePipelineState, Device};

struct Gpu {
    device: Device,
    queue: mtl::CommandQueue,
    library: mtl::Library,
}

impl Gpu {
    fn new(src: &str) -> Self {
        let device = mtl::system_default().expect("no Metal device");
        let t = Instant::now();
        let library =
            mtl::library(&device, src).unwrap_or_else(|e| panic!("MSL compile failed:\n{e}"));
        println!(
            "MSL {:.0} KiB compiled in {:.2} s",
            src.len() as f64 / 1024.0,
            t.elapsed().as_secs_f64()
        );
        let queue = mtl::command_queue(&device).unwrap();
        Self {
            device,
            queue,
            library,
        }
    }

    fn pipeline(&self, name: &str) -> ComputePipelineState {
        let f = mtl::function(&self.library, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        mtl::pipeline(&self.device, &f).unwrap_or_else(|e| panic!("pipeline {name}: {e}"))
    }

    fn words(&self, w: &[u32]) -> Buffer {
        let w = if w.is_empty() { &[0u32][..] } else { w };
        // SAFETY: `w` is readable for its byte length.
        unsafe {
            mtl::buffer_with_data(
                &self.device,
                NonNull::from(w).cast(),
                std::mem::size_of_val(w),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .expect("buffer")
    }

    /// One dispatch of `threads` over the probe ABI. Returns `out_words` words of `O` and the
    /// wall time of the command buffer.
    fn run(
        &self,
        pso: &ComputePipelineState,
        a: &[u32],
        b: &[u32],
        p: [u32; 4],
        threads: usize,
        out_words: usize,
    ) -> (Vec<u32>, f64) {
        let (ba, bb, bp) = (self.words(a), self.words(b), self.words(&p));
        let out = self.words(&vec![0xdead_beefu32; out_words.max(1)]);
        let cb = self.queue.commandBuffer().unwrap();
        let enc = mtl::encoder(&cb);
        enc.setComputePipelineState(pso);
        mtl::set_buffer(&enc, 0, &ba, 0);
        mtl::set_buffer(&enc, 1, &bb, 0);
        mtl::set_buffer(&enc, 2, &out, 0);
        mtl::set_buffer(&enc, 3, &bp, 0);
        let tg = pso.maxTotalThreadsPerThreadgroup().min(256);
        enc.dispatchThreads_threadsPerThreadgroup(mtl::size(threads), mtl::size(tg));
        enc.endEncoding();
        let t = Instant::now();
        cb.commit();
        cb.waitUntilCompleted();
        let dt = t.elapsed().as_secs_f64();
        assert_eq!(
            cb.status(),
            objc2_metal::MTLCommandBufferStatus::Completed,
            "command buffer {}",
            mtl::status_name(cb.status())
        );
        // SAFETY: shared storage of `out_words` u32s, written by a completed command buffer.
        let got =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const u32, out_words) }
                .to_vec();
        (got, dt)
    }
}

fn check(style: PointStyle, fq_mul_rolled: bool) {
    let o = Options {
        point_style: style,
        fq_mul_rolled,
        ..Options::default_for(Dialect::Msl)
    };
    let gpu = Gpu::new(&module(Dialect::Msl, &o));
    let mut checked = 0;
    for (k, p) in PROBES.iter().enumerate() {
        let pso = gpu.pipeline(p.name);
        for c in cases(p, 4096, 0x3E7A + k as u64) {
            let (got, _) = gpu.run(&pso, &c.a, &c.b, [c.n as u32, 0, c.z, 0], c.n, c.want.len());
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
    println!("{}: {checked} probe elements bit-equal to the CPU", o.tag());
}

#[test]
fn bls12_381_msl_matches_the_cpu_straight() {
    check(PointStyle::Straight, true);
    check(PointStyle::Straight, false);
}

#[test]
fn bls12_381_msl_matches_the_cpu_microcoded() {
    check(PointStyle::Microcoded, true);
    check(PointStyle::Microcoded, false);
}

/// The complete projective formulas (`emit::complete`) for both groups, through the
/// XYZZ conversions the constant-work kernels use: `a + b`, `2a` and a select of the two
/// inputs, on random pairs and on the cases the XYZZ formulas branch on (doubling by
/// addition, cancellation, the identity on either side and both), against ark.
#[test]
fn bls12_381_complete_formulas_match_ark() {
    use ark_ec::{AdditiveGroup, CurveGroup, PrimeGroup};
    use ark_std::UniformRand;
    use snarkrs_field::bls12_381::{Fr, G1Projective, G2Projective};
    use snarkrs_gpu_layout::bls12_381::emit::{complete, curve, field, point::Group};
    use snarkrs_gpu_layout::bls12_381::{PackedG1Xyzz, PackedG2Xyzz};

    const KERNELS: &str = r#"
#define PROJ_KERNEL(G, P, X) \
kernel void proj_##G(device const X* a [[buffer(0)]], device const X* b [[buffer(1)]], \
                     device X* out [[buffer(2)]], constant uint4& p [[buffer(3)]], \
                     uint gid [[thread_position_in_grid]]) { \
    if (gid >= p.x) { return; } \
    P u = bls_##G##_proj_from_xyzz(a[gid]); \
    P v = bls_##G##_proj_from_xyzz(b[gid]); \
    out[3u * gid] = bls_##G##_proj_to_xyzz(bls_##G##_proj_add(u, v)); \
    out[3u * gid + 1u] = bls_##G##_proj_to_xyzz(bls_##G##_proj_dbl(u)); \
    out[3u * gid + 2u] = bls_##G##_proj_to_xyzz(bls_##G##_proj_select((gid & 1u) != 0u, u, v)); \
}
PROJ_KERNEL(g1, BlsG1Proj, BlsG1Xyzz)
PROJ_KERNEL(g2, BlsG2Proj, BlsG2Xyzz)
"#;
    let o = Options::default_for(Dialect::Msl);
    let mut src = field(Dialect::Msl, &o);
    for g in [Group::G1, Group::G2] {
        src.push_str(&curve(Dialect::Msl, &o, g));
        src.push_str(&complete::emit(Dialect::Msl, g));
    }
    src.push_str(KERNELS);
    let gpu = Gpu::new(&src);
    let mut rng = ark_std::test_rng();

    fn words<T>(v: &[T]) -> Vec<u32> {
        // SAFETY: the packed points are `repr(C)` arrays of `u32` limbs.
        unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u32, std::mem::size_of_val(v) / 4)
        }
        .to_vec()
    }
    /// Random pairs, then (a, a), (a, -a), (0, a), (a, 0) and (0, 0).
    fn pairs<P: PrimeGroup>(mut r: impl FnMut() -> P) -> Vec<(P, P)> {
        let mut out: Vec<(P, P)> = (0..64).map(|_| (r(), r())).collect();
        let a = r();
        out.extend([
            (a, a),
            (a, -a),
            (P::zero(), a),
            (a, P::zero()),
            (P::zero(), P::zero()),
        ]);
        out
    }

    // An XYZZ input with ZZ != 1: 2P from P's affine lift, through the host's raw layer.
    let g1 = pairs(|| G1Projective::generator() * Fr::rand(&mut rng));
    let lift1 = |p: &G1Projective| {
        let a = p.into_affine();
        let mut x = PackedG1Xyzz::from_affine(&a).to_raw();
        x.add_assign(&PackedG1Xyzz::from_affine(&a).to_raw());
        (PackedG1Xyzz::from_raw(&x), p.double())
    };
    let (a, b): (Vec<_>, Vec<_>) = g1.iter().map(|(p, q)| (lift1(p), lift1(q))).unzip();
    let n = a.len();
    let pso = gpu.pipeline("proj_g1");
    let (got, _) = gpu.run(
        &pso,
        &words(&a.iter().map(|x| x.0).collect::<Vec<_>>()),
        &words(&b.iter().map(|x| x.0).collect::<Vec<_>>()),
        [n as u32, 0, 0, 0],
        n,
        3 * n * 48,
    );
    for i in 0..n {
        let out = |k: usize| {
            let w = &got[(3 * i + k) * 48..(3 * i + k + 1) * 48];
            // SAFETY: 48 words are one packed G1 XYZZ point.
            unsafe { *(w.as_ptr() as *const PackedG1Xyzz) }.to_projective()
        };
        let (u, v) = (a[i].1, b[i].1);
        assert_eq!(out(0), u + v, "g1 add {i}");
        assert_eq!(out(1), u.double(), "g1 dbl {i}");
        assert_eq!(out(2), if i % 2 == 1 { u } else { v }, "g1 select {i}");
    }

    let g2 = pairs(|| G2Projective::generator() * Fr::rand(&mut rng));
    let lift2 = |p: &G2Projective| {
        let a = p.into_affine();
        let mut x = PackedG2Xyzz::from_affine(&a).to_raw();
        x.add_assign(&PackedG2Xyzz::from_affine(&a).to_raw());
        (PackedG2Xyzz::from_raw(&x), p.double())
    };
    let (a, b): (Vec<_>, Vec<_>) = g2.iter().map(|(p, q)| (lift2(p), lift2(q))).unzip();
    let n = a.len();
    let pso = gpu.pipeline("proj_g2");
    let (got, _) = gpu.run(
        &pso,
        &words(&a.iter().map(|x| x.0).collect::<Vec<_>>()),
        &words(&b.iter().map(|x| x.0).collect::<Vec<_>>()),
        [n as u32, 0, 0, 0],
        n,
        3 * n * 96,
    );
    for i in 0..n {
        let out = |k: usize| {
            let w = &got[(3 * i + k) * 96..(3 * i + k + 1) * 96];
            // SAFETY: 96 words are one packed G2 XYZZ point.
            unsafe { *(w.as_ptr() as *const PackedG2Xyzz) }.to_projective()
        };
        let (u, v) = (a[i].1, b[i].1);
        assert_eq!(out(0), u + v, "g2 add {i}");
        assert_eq!(out(1), u.double(), "g2 dbl {i}");
        assert_eq!(out(2), if i % 2 == 1 { u } else { v }, "g2 select {i}");
    }
    println!("complete formulas: {n} G1 and G2 cases each equal ark");
}

/// BN254 chains over `msm.metal`'s own routines, the same ABI as the BLS bench kernels.
const BN254_BENCH: &str = r#"
template <typename T, uint W>
inline T bn_load(device const uint* src, uint at) {
    T x;
    thread uint* d = (thread uint*)&x;
    for (uint k = 0; k < W; k++) { d[k] = src[at * W + k]; }
    return x;
}
template <typename T, uint W>
inline void bn_store(device uint* dst, uint at, T x) {
    thread uint* s = (thread uint*)&x;
    for (uint k = 0; k < W; k++) { dst[at * W + k] = s[k]; }
}
kernel void bn_bench_fq_mul(device const uint* A [[buffer(0)]], device const uint* B [[buffer(1)]],
                            device uint* O [[buffer(2)]], constant uint4& P [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= P.x) { return; }
    Fq x = bn_load<Fq, 8>(A, gid & 255u);
    Fq y = bn_load<Fq, 8>(B, (gid + 1u) & 255u);
    for (uint i = 0; i < P.y; i++) { x = fq_mul(x, y); }
    bn_store<Fq, 8>(O, gid, x);
}
kernel void bn_bench_fq2_mul(device const uint* A [[buffer(0)]], device const uint* B [[buffer(1)]],
                             device uint* O [[buffer(2)]], constant uint4& P [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= P.x) { return; }
    Fq2 x = bn_load<Fq2, 16>(A, gid & 255u);
    Fq2 y = bn_load<Fq2, 16>(B, (gid + 1u) & 255u);
    for (uint i = 0; i < P.y; i++) { x = fq2_mul(x, y); }
    bn_store<Fq2, 16>(O, gid, x);
}
kernel void bn_bench_g1_madd(device const uint* A [[buffer(0)]], device const uint* B [[buffer(1)]],
                             device uint* O [[buffer(2)]], constant uint4& P [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= P.x) { return; }
    Xyzz<Fq> x = bn_load<Xyzz<Fq>, 32>(A, gid & 255u);
    Aff<Fq> y = bn_load<Aff<Fq>, 16>(B, (gid + 1u) & 255u);
    for (uint i = 0; i < P.y; i++) { x = pt_madd(x, y); }
    bn_store<Xyzz<Fq>, 32>(O, gid, x);
}
kernel void bn_bench_g2_madd(device const uint* A [[buffer(0)]], device const uint* B [[buffer(1)]],
                             device uint* O [[buffer(2)]], constant uint4& P [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= P.x) { return; }
    Xyzz<Fq2> x = bn_load<Xyzz<Fq2>, 64>(A, gid & 255u);
    Aff<Fq2> y = bn_load<Aff<Fq2>, 32>(B, (gid + 1u) & 255u);
    for (uint i = 0; i < P.y; i++) { x = pt_madd(x, y); }
    bn_store<Xyzz<Fq2>, 64>(O, gid, x);
}
"#;

/// Seeds for a chain: 256 elements of type `t` for `A` and `B`, from the oracle's random
/// cases (canonical values; points on the curve, so a madd chain stays on it).
fn seeds(a: Ty, b: Ty) -> (Vec<u32>, Vec<u32>) {
    let probe = |t: Ty| {
        PROBES
            .iter()
            .find(|p| p.a == t || p.b == t)
            .unwrap_or_else(|| panic!("no probe over {t:?}"))
    };
    let take =
        |t: Ty, src: &dyn Fn(&snarkrs_gpu_layout::bls12_381::emit::probe::Case) -> Vec<u32>| {
            let p = probe(t);
            let c = &cases(p, 300, 0xBE7C)[0];
            let w = src(c);
            let n = t.words();
            // skip the edge block, keep 256 random elements
            w[w.len() - 256 * n..].to_vec()
        };
    let pick = |t: Ty| -> Vec<u32> {
        let p = probe(t);
        if p.a == t {
            take(t, &|c| c.a.clone())
        } else {
            take(t, &|c| c.b.clone())
        }
    };
    (pick(a), pick(b))
}

/// Best of `reps` chain runs, in operations per second.
fn rate(
    gpu: &Gpu,
    name: &str,
    a: &[u32],
    b: &[u32],
    words: usize,
    threads: usize,
    iters: u32,
) -> f64 {
    let pso = gpu.pipeline(name);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let (_, dt) = gpu.run(
            &pso,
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

#[test]
#[ignore = "GPU timing; run alone under the bench lock"]
fn bls12_381_throughput() {
    let threads = 1 << 18;
    let mut rows = Vec::new();
    let d = Options::default_for(Dialect::Msl);
    for o in [
        Options {
            fq_mul_rolled: false,
            ..d
        },
        Options {
            fq_mul_rolled: true,
            ..d
        },
        Options {
            point_style: PointStyle::Microcoded,
            fq_mul_rolled: false,
            ..d
        },
        Options {
            point_style: PointStyle::Microcoded,
            fq_mul_rolled: true,
            ..d
        },
    ] {
        let gpu = Gpu::new(&module(Dialect::Msl, &o));
        for b in BENCHES {
            let (sa, sb) = seeds(b.a, b.b);
            let iters = match b.a {
                Ty::Fq | Ty::Fr => 256,
                Ty::Fq2 => 64,
                _ => 16,
            };
            let r = rate(&gpu, b.name, &sa, &sb, b.a.words(), threads, iters);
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

    // BN254 through msm.metal, seeded from the same kind of values: any canonical limbs work
    // for the field chains, and the madd chains only need well-formed points, so they take
    // BN254 points from the packed layout.
    use snarkrs_field::{CurveGroup, G1Projective, G2Projective, PrimeGroup};
    use snarkrs_gpu_layout::{
        as_bytes, testrng::SplitMix64, PackedFq, PackedFq2, PackedG1Affine, PackedG2Affine,
    };
    let mut rng = SplitMix64(7);
    let to_words = |b: &[u8]| -> Vec<u32> {
        b.chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let fq: Vec<PackedFq> = (0..256)
        .map(|_| PackedFq::from_fq(&(G1Projective::generator() * rng.next_fr()).into_affine().x))
        .collect();
    let g1: Vec<PackedG1Affine> = (0..256)
        .map(|_| {
            PackedG1Affine::from_affine(&(G1Projective::generator() * rng.next_fr()).into_affine())
        })
        .collect();
    let g2: Vec<PackedG2Affine> = (0..256)
        .map(|_| {
            PackedG2Affine::from_affine(&(G2Projective::generator() * rng.next_fr()).into_affine())
        })
        .collect();
    let fq2: Vec<PackedFq2> = g2.iter().map(|p| p.x).collect();
    // XYZZ seeds with ZZ = ZZZ = 1 (Montgomery one = R mod q, the first Fq limbs of `one`).
    let one = PackedFq::from_fq(&snarkrs_field::Fq::from(1u64));
    let lift1: Vec<u32> = g1
        .iter()
        .flat_map(|p| {
            let mut w = to_words(as_bytes(&[*p]));
            w.extend(to_words(as_bytes(&[one, one])));
            w
        })
        .collect();
    let zero = PackedFq::ZERO;
    let lift2: Vec<u32> = g2
        .iter()
        .flat_map(|p| {
            let mut w = to_words(as_bytes(&[*p]));
            w.extend(to_words(as_bytes(&[one, zero, one, zero])));
            w
        })
        .collect();
    let gpu = Gpu::new(&format!("{FR_MSL}\n{MSM_MSL}\n{BN254_BENCH}"));
    let w_fq = to_words(as_bytes(&fq));
    let w_fq2 = to_words(as_bytes(&fq2));
    let w_g1 = to_words(as_bytes(&g1));
    let w_g2 = to_words(as_bytes(&g2));
    for (name, a, b, words, iters) in [
        ("bn_bench_fq_mul", &w_fq, &w_fq, 8, 256),
        ("bn_bench_fq2_mul", &w_fq2, &w_fq2, 16, 64),
        ("bn_bench_g1_madd", &lift1, &w_g1, 32, 16),
        ("bn_bench_g2_madd", &lift2, &w_g2, 64, 16),
    ] {
        let r = rate(&gpu, name, a, b, words, threads, iters);
        rows.push((
            format!("BN254 {} (msm.metal)", name.trim_start_matches("bn_bench_")),
            r,
        ));
    }

    println!("\n{threads} threads, dependent chains, best of 5:");
    for (label, r) in &rows {
        println!("  {label:<44} {:>9.1} M/s", r / 1e6);
    }
}
