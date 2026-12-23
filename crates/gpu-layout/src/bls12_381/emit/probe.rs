//! Probe and bench entry points over the emitted prelude, one ABI for every dialect.
//!
//! Each backend's correctness harness, and later a browser `?selftest`, compiles
//! [`module`] and runs [`PROBES`] against the CPU: binding 0 is `A`, 1 `B`, 2 `O` (all flat
//! `u32` word arrays, the packed layouts of [`super::super`] back to back), 3 `P`, a
//! `uint4` whose `x` is the element count. Element `i` of a probe reads `A` and `B` at
//! `i * words` and writes `O` at `i * words` of its output type. A `vm` probe takes the kind
//! from `P.z` masked to add or doubling, the run-time kinds the window reduction passes, and
//! `vm_madd` passes a literal madd, as the first segmented level does: WebKit on iOS 26.0
//! does not build a G2 kernel whose kind may be any of the three. [`BENCHES`] run a dependent chain of `P.y` steps per thread from 256 seeds
//! (element `gid & 255` of `A`, `(gid + 1) & 255` of `B`), so they measure ALU throughput,
//! not memory.
//!
//! The MSL entry points take `(device const uint* A [[buffer(0)]], .., constant uint4& P
//! [[buffer(3)]], uint gid [[thread_position_in_grid]])`; CUDA's are `extern "C"
//! __global__ (const unsigned int* A, const unsigned int* B, unsigned int* O, uint4 P)` on a
//! 1-D grid; WGSL's are `@workgroup_size(64)` with the four module-scope bindings in group 0.

use std::fmt::Write as _;

use super::{Dialect, Options};

/// A probe operand or result type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Fq,
    Fr,
    Fq2,
    G1Aff,
    G1Xyzz,
    G2Aff,
    G2Xyzz,
    /// One `u32`: predicate bits.
    Word,
}

impl Ty {
    /// `u32` words per element.
    pub const fn words(self) -> usize {
        match self {
            Self::Fq => 12,
            Self::Fr => 8,
            Self::Fq2 | Self::G1Aff => 24,
            Self::G1Xyzz | Self::G2Aff => 48,
            Self::G2Xyzz => 96,
            Self::Word => 1,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Fq => "BlsFq",
            Self::Fr => "BlsFr",
            Self::Fq2 => "BlsFq2",
            Self::G1Aff => "BlsG1Aff",
            Self::G1Xyzz => "BlsG1Xyzz",
            Self::G2Aff => "BlsG2Aff",
            Self::G2Xyzz => "BlsG2Xyzz",
            Self::Word => unreachable!(),
        }
    }

    /// Paths to every limb array, in wire order.
    fn paths(self) -> Vec<(String, usize)> {
        let fq2 = |p: &str| vec![(format!("{p}.c0"), 12), (format!("{p}.c1"), 12)];
        match self {
            Self::Fq => vec![(String::new(), 12)],
            Self::Fr => vec![(String::new(), 8)],
            Self::Fq2 => fq2(""),
            Self::G1Aff => vec![(".x".into(), 12), (".y".into(), 12)],
            Self::G1Xyzz => ["x", "y", "zz", "zzz"]
                .iter()
                .map(|c| (format!(".{c}"), 12))
                .collect(),
            Self::G2Aff => [fq2(".x"), fq2(".y")].concat(),
            Self::G2Xyzz => ["x", "y", "zz", "zzz"]
                .iter()
                .flat_map(|c| fq2(&format!(".{c}")))
                .collect(),
            Self::Word => unreachable!(),
        }
    }
}

/// One probe: `O[i] = expr(A[i], B[i])`. For a [`Ty::Word`] result, `expr` is a `;`-separated
/// list of booleans and bit `k` of the word is the `k`-th.
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub name: &'static str,
    pub a: Ty,
    pub b: Ty,
    pub out: Ty,
    pub expr: &'static str,
}

macro_rules! p {
    ($name:literal, $a:ident, $b:ident, $out:ident, $expr:literal) => {
        Probe {
            name: $name,
            a: Ty::$a,
            b: Ty::$b,
            out: Ty::$out,
            expr: $expr,
        }
    };
}

/// Every probe. Names are the entry points.
pub const PROBES: &[Probe] = &[
    p!("bls_probe_fq_add", Fq, Fq, Fq, "bls_fq_add(a, b)"),
    p!("bls_probe_fq_sub", Fq, Fq, Fq, "bls_fq_sub(a, b)"),
    p!("bls_probe_fq_neg", Fq, Fq, Fq, "bls_fq_neg(a)"),
    p!("bls_probe_fq_dbl", Fq, Fq, Fq, "bls_fq_dbl(a)"),
    p!("bls_probe_fq_mul", Fq, Fq, Fq, "bls_fq_mul(a, b)"),
    p!("bls_probe_fq_sqr", Fq, Fq, Fq, "bls_fq_sqr(a)"),
    p!("bls_probe_fq_to_mont", Fq, Fq, Fq, "bls_fq_to_mont(a)"),
    p!("bls_probe_fq_from_mont", Fq, Fq, Fq, "bls_fq_from_mont(a)"),
    p!(
        "bls_probe_fq_pred",
        Fq,
        Fq,
        Word,
        "bls_fq_is_zero(a); bls_fq_eq(a, b); bls_fq_eq(a, a)"
    ),
    p!("bls_probe_fr_add", Fr, Fr, Fr, "bls_fr_add(a, b)"),
    p!("bls_probe_fr_sub", Fr, Fr, Fr, "bls_fr_sub(a, b)"),
    p!("bls_probe_fr_neg", Fr, Fr, Fr, "bls_fr_neg(a)"),
    p!("bls_probe_fr_mul", Fr, Fr, Fr, "bls_fr_mul(a, b)"),
    p!("bls_probe_fr_sqr", Fr, Fr, Fr, "bls_fr_sqr(a)"),
    p!("bls_probe_fr_to_mont", Fr, Fr, Fr, "bls_fr_to_mont(a)"),
    p!("bls_probe_fr_from_mont", Fr, Fr, Fr, "bls_fr_from_mont(a)"),
    p!(
        "bls_probe_fr_pred",
        Fr,
        Fr,
        Word,
        "bls_fr_is_zero(a); bls_fr_eq(a, b); bls_fr_eq(a, a)"
    ),
    p!("bls_probe_fq2_add", Fq2, Fq2, Fq2, "bls_fq2_add(a, b)"),
    p!("bls_probe_fq2_sub", Fq2, Fq2, Fq2, "bls_fq2_sub(a, b)"),
    p!("bls_probe_fq2_neg", Fq2, Fq2, Fq2, "bls_fq2_neg(a)"),
    p!("bls_probe_fq2_dbl", Fq2, Fq2, Fq2, "bls_fq2_dbl(a)"),
    p!("bls_probe_fq2_conj", Fq2, Fq2, Fq2, "bls_fq2_conj(a)"),
    p!("bls_probe_fq2_mul", Fq2, Fq2, Fq2, "bls_fq2_mul(a, b)"),
    p!("bls_probe_fq2_sqr", Fq2, Fq2, Fq2, "bls_fq2_sqr(a)"),
    p!(
        "bls_probe_fq2_pred",
        Fq2,
        Fq2,
        Word,
        "bls_fq2_is_zero(a); bls_fq2_eq(a, b); bls_fq2_eq(a, a)"
    ),
    p!(
        "bls_probe_g1_add",
        G1Xyzz,
        G1Xyzz,
        G1Xyzz,
        "bls_g1_add(a, b)"
    ),
    p!(
        "bls_probe_g1_madd",
        G1Xyzz,
        G1Aff,
        G1Xyzz,
        "bls_g1_madd(a, b)"
    ),
    p!("bls_probe_g1_dbl", G1Xyzz, G1Xyzz, G1Xyzz, "bls_g1_dbl(a)"),
    p!("bls_probe_g1_neg", G1Xyzz, G1Xyzz, G1Xyzz, "bls_g1_neg(a)"),
    p!(
        "bls_probe_g1_from_affine",
        G1Aff,
        G1Aff,
        G1Xyzz,
        "bls_g1_from_affine(a)"
    ),
    p!(
        "bls_probe_g1_vm",
        G1Xyzz,
        G1Xyzz,
        G1Xyzz,
        "bls_g1_vm(P.z & 2u, a, b)"
    ),
    p!(
        "bls_probe_g1_vm_madd",
        G1Xyzz,
        G1Xyzz,
        G1Xyzz,
        "bls_g1_vm(1u, a, b)"
    ),
    p!(
        "bls_probe_g2_add",
        G2Xyzz,
        G2Xyzz,
        G2Xyzz,
        "bls_g2_add(a, b)"
    ),
    p!(
        "bls_probe_g2_madd",
        G2Xyzz,
        G2Aff,
        G2Xyzz,
        "bls_g2_madd(a, b)"
    ),
    p!("bls_probe_g2_dbl", G2Xyzz, G2Xyzz, G2Xyzz, "bls_g2_dbl(a)"),
    p!("bls_probe_g2_neg", G2Xyzz, G2Xyzz, G2Xyzz, "bls_g2_neg(a)"),
    p!(
        "bls_probe_g2_from_affine",
        G2Aff,
        G2Aff,
        G2Xyzz,
        "bls_g2_from_affine(a)"
    ),
    p!(
        "bls_probe_g2_vm",
        G2Xyzz,
        G2Xyzz,
        G2Xyzz,
        "bls_g2_vm(P.z & 2u, a, b)"
    ),
    p!(
        "bls_probe_g2_vm_madd",
        G2Xyzz,
        G2Xyzz,
        G2Xyzz,
        "bls_g2_vm(1u, a, b)"
    ),
];

/// A throughput chain: `x = step(x, y)` `P.y` times, `x` of type `a` from `A`, `y` of type
/// `b` from `B`.
#[derive(Clone, Copy, Debug)]
pub struct Bench {
    pub name: &'static str,
    pub a: Ty,
    pub b: Ty,
    pub step: &'static str,
}

pub const BENCHES: &[Bench] = &[
    Bench {
        name: "bls_bench_fq_mul",
        a: Ty::Fq,
        b: Ty::Fq,
        step: "bls_fq_mul(x, y)",
    },
    Bench {
        name: "bls_bench_fr_mul",
        a: Ty::Fr,
        b: Ty::Fr,
        step: "bls_fr_mul(x, y)",
    },
    Bench {
        name: "bls_bench_fq2_mul",
        a: Ty::Fq2,
        b: Ty::Fq2,
        step: "bls_fq2_mul(x, y)",
    },
    Bench {
        name: "bls_bench_g1_madd",
        a: Ty::G1Xyzz,
        b: Ty::G1Aff,
        step: "bls_g1_madd(x, y)",
    },
    Bench {
        name: "bls_bench_g2_madd",
        a: Ty::G2Xyzz,
        b: Ty::G2Aff,
        step: "bls_g2_madd(x, y)",
    },
];

fn entry(d: Dialect, name: &str) -> String {
    match d {
        Dialect::Msl => format!(
            "kernel void {name}(device const uint* A [[buffer(0)]], device const uint* B [[buffer(1)]],\n\
             \x20                  device uint* O [[buffer(2)]], constant uint4& P [[buffer(3)]],\n\
             \x20                  uint gid [[thread_position_in_grid]]) {{\n"
        ),
        Dialect::Cuda => format!(
            "extern \"C\" __global__ void {name}(const unsigned int* A, const unsigned int* B, unsigned int* O, uint4 P) {{\n\
             \x20   unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        ),
        Dialect::Wgsl => format!(
            "@compute @workgroup_size(64)\nfn {name}(@builtin(global_invocation_id) g3_: vec3<u32>) {{\n    let gid = g3_.x;\n"
        ),
    }
}

/// `var` of type `t` loaded from `buf` at element `idx`, every limb a literal offset.
fn load(d: Dialect, s: &mut String, var: &str, t: Ty, buf: &str, idx: &str) {
    let w = t.words();
    writeln!(
        s,
        "    {}",
        d.let_(d.u32(), &format!("{var}_at"), &format!("({idx}) * {w}u"))
    )
    .unwrap();
    writeln!(s, "    {}", d.decl(t.name(), var)).unwrap();
    let mut off = 0;
    for (path, n) in t.paths() {
        for k in 0..n {
            writeln!(s, "    {var}{path}.v[{k}] = {buf}[{var}_at + {off}u];").unwrap();
            off += 1;
        }
    }
}

fn store(d: Dialect, s: &mut String, var: &str, t: Ty) {
    let w = t.words();
    writeln!(s, "    {}", d.let_(d.u32(), "o_at", &format!("gid * {w}u"))).unwrap();
    let mut off = 0;
    for (path, n) in t.paths() {
        for k in 0..n {
            writeln!(s, "    O[o_at + {off}u] = {var}{path}.v[{k}];").unwrap();
            off += 1;
        }
    }
}

/// The bindings, then every probe and bench entry point. Needs [`super::prelude`] in front.
pub fn kernels(d: Dialect) -> String {
    let mut s = String::from("\n// ---- probe and bench entry points ----\n");
    if d == Dialect::Wgsl {
        s.push_str(
            "@group(0) @binding(0) var<storage, read> A: array<u32>;\n\
             @group(0) @binding(1) var<storage, read> B: array<u32>;\n\
             @group(0) @binding(2) var<storage, read_write> O: array<u32>;\n\
             @group(0) @binding(3) var<uniform> P: vec4<u32>;\n",
        );
    }
    for p in PROBES {
        s.push('\n');
        s.push_str(&entry(d, p.name));
        writeln!(s, "    if (gid >= P.x) {{ return; }}").unwrap();
        load(d, &mut s, "a", p.a, "A", "gid");
        load(d, &mut s, "b", p.b, "B", "gid");
        if p.out == Ty::Word {
            let bits = p
                .expr
                .split(';')
                .enumerate()
                .map(|(k, e)| d.sel("0u", &format!("{}u", 1u32 << k), e.trim()))
                .collect::<Vec<_>>()
                .join(" | ");
            writeln!(s, "    O[gid] = {bits};").unwrap();
        } else {
            writeln!(s, "    {}", d.let_(p.out.name(), "r", p.expr)).unwrap();
            store(d, &mut s, "r", p.out);
        }
        s.push_str("}\n");
    }
    for b in BENCHES {
        s.push('\n');
        s.push_str(&entry(d, b.name));
        writeln!(s, "    if (gid >= P.x) {{ return; }}").unwrap();
        load(d, &mut s, "x0", b.a, "A", "gid & 255u");
        load(d, &mut s, "y", b.b, "B", "(gid + 1u) & 255u");
        writeln!(s, "    {}", d.var(b.a.name(), "x", "x0")).unwrap();
        writeln!(s, "    {}", d.for_("it", "P.y")).unwrap();
        writeln!(s, "        x = {};\n    }}", b.step).unwrap();
        store(d, &mut s, "x", b.a);
        s.push_str("}\n");
    }
    s
}

/// [`super::prelude`] plus [`kernels`]: one self-contained source.
pub fn module(d: Dialect, o: &Options) -> String {
    let mut s = super::prelude(d, o);
    s.push_str(&kernels(d));
    s
}

// ---------------------------------------------------------------------------
// The CPU oracle
// ---------------------------------------------------------------------------

/// One dispatch of a probe: `n` elements of `A` and `B`, `z` for `P.z`, and the words the
/// CPU says `O` must hold.
#[derive(Clone, Debug)]
pub struct Case {
    pub n: usize,
    pub z: u32,
    pub a: Vec<u32>,
    pub b: Vec<u32>,
    pub want: Vec<u32>,
}

/// Inputs and expected outputs for `p`: edge operands first (the conditional subtraction's
/// boundaries, `q - 1`, `q - 2^32`, the doubling and cancelling point pairs, identities,
/// `(0, 0)` bases), then `random` random ones. A `vm` probe gets one case per kind. The
/// expectation is the CPU raw layer (`snarkrs_field::bls12_381::{raw, point}`), so a pass
/// is bit equality with the CPU prover, XYZZ limbs included.
pub fn cases(p: &Probe, random: usize, seed: u64) -> Vec<Case> {
    oracle::cases(p, random, seed)
}

mod oracle {
    use super::{Case, Probe, Ty};
    use crate::bls12_381::{pow2_mod, FQ_MODULUS, FR_MODULUS};
    use crate::testrng::SplitMix64;
    use ark_ff::{BigInt, PrimeField};
    use snarkrs_field::bls12_381::point::Xyzz;
    use snarkrs_field::bls12_381::raw::{RawFq, RawFq2, RawFr};
    use snarkrs_field::bls12_381::{Fq, Fr, G1Projective, G2Projective};
    use snarkrs_field::mont::MontField;
    use snarkrs_field::{CurveGroup, PrimeGroup};

    fn join<const N: usize, const M: usize>(v: [u32; M]) -> [u64; N] {
        let mut out = [0u64; N];
        for (i, w) in out.iter_mut().enumerate() {
            *w = u64::from(v[2 * i]) | (u64::from(v[2 * i + 1]) << 32);
        }
        out
    }

    fn sub_limbs<const M: usize>(a: [u32; M], b: [u32; M]) -> [u32; M] {
        let mut out = [0u32; M];
        let mut bw = 0u64;
        for i in 0..M {
            let d = u64::from(a[i])
                .wrapping_sub(u64::from(b[i]))
                .wrapping_sub(bw);
            out[i] = d as u32;
            bw = (d >> 63) & 1;
        }
        assert_eq!(bw, 0);
        out
    }

    /// Canonical limb patterns that random draws never produce.
    fn edges<const M: usize>(m: [u32; M]) -> Vec<[u32; M]> {
        let k = |i: usize, w: u32| {
            let mut x = [0u32; M];
            x[i] = w;
            x
        };
        let mut half = [0u32; M];
        for i in 0..M {
            half[i] = (m[i] >> 1) | if i + 1 < M { m[i + 1] << 31 } else { 0 };
        }
        let mut ones = [u32::MAX; M];
        ones[M - 1] = m[M - 1] - 1;
        vec![
            [0; M],
            k(0, 1),
            k(0, 2),
            sub_limbs(m, k(0, 1)),
            sub_limbs(m, k(0, 2)),
            sub_limbs(m, k(1, 1)),
            sub_limbs(m, k(M / 2, 1)),
            half,
            sub_limbs(m, half),
            k(0, u32::MAX),
            ones,
            k(M - 1, m[M - 1] - 1),
            pow2_mod(&m, 32 * M as u32),
        ]
    }

    trait W {
        fn push(&self, out: &mut Vec<u32>);
    }
    impl W for RawFq {
        fn push(&self, out: &mut Vec<u32>) {
            for w in self.0 {
                out.extend([w as u32, (w >> 32) as u32]);
            }
        }
    }
    impl W for RawFr {
        fn push(&self, out: &mut Vec<u32>) {
            for w in self.0 {
                out.extend([w as u32, (w >> 32) as u32]);
            }
        }
    }
    impl W for RawFq2 {
        fn push(&self, out: &mut Vec<u32>) {
            self.c0.push(out);
            self.c1.push(out);
        }
    }
    impl<F: W> W for Xyzz<F> {
        fn push(&self, out: &mut Vec<u32>) {
            for c in [&self.x, &self.y, &self.zz, &self.zzz] {
                c.push(out);
            }
        }
    }
    impl<F: W> W for [F; 2] {
        fn push(&self, out: &mut Vec<u32>) {
            self[0].push(out);
            self[1].push(out);
        }
    }

    fn words<T: W>(xs: &[T]) -> Vec<u32> {
        let mut out = Vec::new();
        for x in xs {
            x.push(&mut out);
        }
        out
    }

    fn rand_fq(rng: &mut SplitMix64) -> RawFq {
        RawFq::from_fq(&crate::bls12_381::testrng::fq(rng))
    }

    fn fq_vals(n: usize, rng: &mut SplitMix64) -> Vec<RawFq> {
        let e: Vec<RawFq> = edges(FQ_MODULUS)
            .into_iter()
            .map(|v| RawFq(join(v)))
            .collect();
        let mut v: Vec<RawFq> = Vec::new();
        // every ordered pair of edges lands in (a, b) through the two index maps below
        for i in 0..e.len() * e.len() {
            v.push(e[i % e.len()]);
        }
        v.extend((0..n).map(|_| rand_fq(rng)));
        v
    }

    fn pairs<T: Copy>(v: &[T], e: usize) -> Vec<T> {
        // b's edge block is the transpose of a's, so (a, b) runs over all edge pairs.
        (0..v.len())
            .map(|i| {
                if i < e * e {
                    v[(i % e) * e + i / e]
                } else {
                    v[(i * 7 + 3) % v.len()]
                }
            })
            .collect()
    }

    fn fq_unary(op: &str, a: RawFq, b: RawFq) -> RawFq {
        match op {
            "add" => a.add(b),
            "sub" => a.sub(b),
            "neg" => a.neg(),
            "dbl" => a.double(),
            "mul" => a.mul(b),
            "sqr" => a.sqr(),
            // `to_mont` reads the limbs as a standard integer, `from_mont` returns one.
            "to_mont" => RawFq::from_fq(&Fq::from_bigint(BigInt(a.0)).unwrap()),
            "from_mont" => RawFq(a.to_fq().into_bigint().0),
            _ => panic!("fq op {op}"),
        }
    }

    fn fr_op(op: &str, a: RawFr, b: RawFr) -> RawFr {
        match op {
            "add" => a.add(b),
            "sub" => a.sub(b),
            "neg" => a.neg(),
            "mul" => a.mul(b),
            "sqr" => a.sqr(),
            "to_mont" => RawFr::from_fr(&Fr::from_bigint(BigInt(a.0)).unwrap()),
            "from_mont" => RawFr(a.to_fr().into_bigint().0),
            _ => panic!("fr op {op}"),
        }
    }

    fn fq2_op(op: &str, a: RawFq2, b: RawFq2) -> RawFq2 {
        match op {
            "add" => a.add(b),
            "sub" => a.sub(b),
            "neg" => a.neg(),
            "dbl" => a.double(),
            "conj" => a.conj(),
            "mul" => a.mul(b),
            "sqr" => a.sqr(),
            _ => panic!("fq2 op {op}"),
        }
    }

    fn pred<T: PartialEq + Copy>(a: T, b: T, zero: T) -> u32 {
        u32::from(a == zero) | (u32::from(a == b) << 1) | 4
    }

    /// The coordinate fields of the two groups, as the oracle needs them.
    trait Coord: MontField<Norm = RawFq> + W {
        fn rand(rng: &mut SplitMix64) -> Self;
        fn points(n: usize, rng: &mut SplitMix64) -> Vec<[Self; 2]>;
    }
    impl Coord for RawFq {
        fn rand(rng: &mut SplitMix64) -> Self {
            rand_fq(rng)
        }
        fn points(n: usize, rng: &mut SplitMix64) -> Vec<[Self; 2]> {
            let step = G1Projective::generator() * crate::bls12_381::testrng::fr(rng);
            let mut acc = G1Projective::generator() * crate::bls12_381::testrng::fr(rng);
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(acc);
                acc += step;
            }
            G1Projective::normalize_batch(&v)
                .iter()
                .map(|p| [RawFq::from_fq(&p.x), RawFq::from_fq(&p.y)])
                .collect()
        }
    }
    impl Coord for RawFq2 {
        fn rand(rng: &mut SplitMix64) -> Self {
            RawFq2 {
                c0: rand_fq(rng),
                c1: rand_fq(rng),
            }
        }
        fn points(n: usize, rng: &mut SplitMix64) -> Vec<[Self; 2]> {
            let step = G2Projective::generator() * crate::bls12_381::testrng::fr(rng);
            let mut acc = G2Projective::generator() * crate::bls12_381::testrng::fr(rng);
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(acc);
                acc += step;
            }
            G2Projective::normalize_batch(&v)
                .iter()
                .map(|p| [RawFq2::from_fq2(&p.x), RawFq2::from_fq2(&p.y)])
                .collect()
        }
    }

    /// `(x, y)` lifted to XYZZ with a random `z`: `(x z^2, y z^3, z^2, z^3)`.
    fn lift<F: Coord>(p: [F; 2], rng: &mut SplitMix64) -> Xyzz<F> {
        let z = F::rand(rng);
        let (zz, zzz) = (z.sqr(), z.sqr().mul(z));
        Xyzz {
            x: p[0].mul(zz),
            y: p[1].mul(zzz),
            zz,
            zzz,
        }
    }

    fn madd<F: Coord>(a: &Xyzz<F>, b: [F; 2]) -> Xyzz<F> {
        if b[0].is_zero() && b[1].is_zero() {
            return *a;
        }
        let mut r = *a;
        r.madd(b[0], b[1]);
        r
    }

    fn add<F: Coord>(a: &Xyzz<F>, b: &Xyzz<F>) -> Xyzz<F> {
        let mut r = *a;
        r.add_assign(b);
        r
    }

    /// XYZZ pairs: identities, equal points under different `z` (doubling), opposite ones
    /// (cancellation), then random.
    fn xyzz_pairs<F: Coord>(n: usize, rng: &mut SplitMix64) -> (Vec<Xyzz<F>>, Vec<Xyzz<F>>) {
        let pts = F::points(n + 8, rng);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let z = Xyzz::<F>::ZERO;
        let p0 = lift(pts[0], rng);
        let p0b = lift(pts[0], rng);
        let neg = lift([pts[1][0], pts[1][1].neg()], rng);
        let p1 = lift(pts[1], rng);
        for (x, y) in [
            (z, p0),
            (p0, z),
            (z, z),
            (p0, p0b),
            (p0, p0),
            (p1, neg),
            (neg, p1),
        ] {
            a.push(x);
            b.push(y);
        }
        for i in 0..n {
            a.push(lift(pts[i + 2], rng));
            b.push(lift(pts[i + 3], rng));
        }
        (a, b)
    }

    /// Accumulator and affine base pairs, edges first.
    fn madd_pairs<F: Coord>(n: usize, rng: &mut SplitMix64) -> (Vec<Xyzz<F>>, Vec<[F; 2]>) {
        let pts = F::points(n + 8, rng);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let inf = [F::ZERO, F::ZERO];
        let p0 = lift(pts[0], rng);
        let z = Xyzz::<F>::ZERO;
        for (x, y) in [
            (z, pts[1]),
            (p0, inf),
            (z, inf),
            (p0, pts[0]),
            (p0, [pts[0][0], pts[0][1].neg()]),
        ] {
            a.push(x);
            b.push(y);
        }
        for i in 0..n {
            a.push(lift(pts[i + 2], rng));
            b.push(pts[i + 3]);
        }
        (a, b)
    }

    fn point_cases<F: Coord>(op: &str, random: usize, rng: &mut SplitMix64) -> Vec<Case> {
        let case =
            |a: Vec<u32>, b: Vec<u32>, want: Vec<u32>, n: usize, z: u32| Case { n, z, a, b, want };
        let junk = |rng: &mut SplitMix64, p: [F; 2]| Xyzz {
            x: p[0],
            y: p[1],
            zz: F::rand(rng),
            zzz: F::rand(rng),
        };
        match op {
            "add" | "dbl" | "neg" => {
                let (a, b) = xyzz_pairs::<F>(random, rng);
                let want: Vec<Xyzz<F>> = (0..a.len())
                    .map(|i| match op {
                        "add" => add(&a[i], &b[i]),
                        "dbl" => a[i].dbl(),
                        _ => a[i].neg(),
                    })
                    .collect();
                vec![case(words(&a), words(&b), words(&want), a.len(), 0)]
            }
            "madd" => {
                let (a, b) = madd_pairs::<F>(random, rng);
                let want: Vec<Xyzz<F>> = (0..a.len()).map(|i| madd(&a[i], b[i])).collect();
                vec![case(words(&a), words(&b), words(&want), a.len(), 0)]
            }
            "from_affine" => {
                let mut b = F::points(random, rng);
                b.insert(0, [F::ZERO, F::ZERO]);
                let want: Vec<Xyzz<F>> = b
                    .iter()
                    .map(|p| {
                        if p[0].is_zero() && p[1].is_zero() {
                            Xyzz::ZERO
                        } else {
                            Xyzz::from_affine(p[0], p[1])
                        }
                    })
                    .collect();
                vec![case(words(&b), words(&b), words(&want), b.len(), 0)]
            }
            "vm" => {
                let (a, b) = xyzz_pairs::<F>(random, rng);
                let add_want: Vec<Xyzz<F>> = (0..a.len()).map(|i| add(&a[i], &b[i])).collect();
                let dbl_want: Vec<Xyzz<F>> = a.iter().map(|p| p.dbl()).collect();
                vec![
                    case(
                        words(&a),
                        words(&b),
                        words(&add_want),
                        a.len(),
                        super::super::PT_ADD,
                    ),
                    case(
                        words(&a),
                        words(&b),
                        words(&dbl_want),
                        a.len(),
                        super::super::PT_DBL,
                    ),
                ]
            }
            "vm_madd" => {
                let (ma, mb) = madd_pairs::<F>(random, rng);
                // b's zz and zzz are junk: the madd kind must not read them.
                let mbx: Vec<Xyzz<F>> = mb.iter().map(|p| junk(rng, *p)).collect();
                let madd_want: Vec<Xyzz<F>> = (0..ma.len()).map(|i| madd(&ma[i], mb[i])).collect();
                vec![case(
                    words(&ma),
                    words(&mbx),
                    words(&madd_want),
                    ma.len(),
                    super::super::PT_MADD,
                )]
            }
            _ => panic!("point op {op}"),
        }
    }

    pub(super) fn cases(p: &Probe, random: usize, seed: u64) -> Vec<Case> {
        let mut rng = SplitMix64(seed);
        let rest = p.name.strip_prefix("bls_probe_").expect("a probe name");
        let (fam, op) = rest.split_once('_').expect("family_op");
        match fam {
            "fq" => {
                let e = edges(FQ_MODULUS).len();
                let a = fq_vals(random, &mut rng);
                let b = pairs(&a, e);
                let want = if p.out == Ty::Word {
                    (0..a.len())
                        .map(|i| pred(a[i], b[i], RawFq::ZERO))
                        .collect()
                } else {
                    words(
                        &(0..a.len())
                            .map(|i| fq_unary(op, a[i], b[i]))
                            .collect::<Vec<_>>(),
                    )
                };
                vec![Case {
                    n: a.len(),
                    z: 0,
                    a: words(&a),
                    b: words(&b),
                    want,
                }]
            }
            "fr" => {
                let ev: Vec<RawFr> = edges(FR_MODULUS)
                    .into_iter()
                    .map(|v| RawFr(join(v)))
                    .collect();
                let e = ev.len();
                let mut a: Vec<RawFr> = (0..e * e).map(|i| ev[i % e]).collect();
                a.extend(
                    (0..random).map(|_| RawFr::from_fr(&crate::bls12_381::testrng::fr(&mut rng))),
                );
                let b = pairs(&a, e);
                let want = if p.out == Ty::Word {
                    (0..a.len())
                        .map(|i| pred(a[i], b[i], RawFr::ZERO))
                        .collect()
                } else {
                    words(
                        &(0..a.len())
                            .map(|i| fr_op(op, a[i], b[i]))
                            .collect::<Vec<_>>(),
                    )
                };
                vec![Case {
                    n: a.len(),
                    z: 0,
                    a: words(&a),
                    b: words(&b),
                    want,
                }]
            }
            "fq2" => {
                let v = fq_vals(random, &mut rng);
                let e = edges(FQ_MODULUS).len();
                // c0 runs over the edges, c1 over their transpose, so mixed-edge elements and
                // the all-zero and all-edge ones all appear.
                let a: Vec<RawFq2> = (0..v.len())
                    .map(|i| RawFq2 {
                        c0: v[i],
                        c1: v[if i < e * e {
                            (i % e) * e + i / e
                        } else {
                            (i + 1) % v.len()
                        }],
                    })
                    .collect();
                let mut b = pairs(&a, e);
                if let Some(x) = b.get_mut(e * e + 1) {
                    *x = a[e * e + 1];
                }
                let want = if p.out == Ty::Word {
                    (0..a.len())
                        .map(|i| pred(a[i], b[i], RawFq2::ZERO))
                        .collect()
                } else {
                    words(
                        &(0..a.len())
                            .map(|i| fq2_op(op, a[i], b[i]))
                            .collect::<Vec<_>>(),
                    )
                };
                vec![Case {
                    n: a.len(),
                    z: 0,
                    a: words(&a),
                    b: words(&b),
                    want,
                }]
            }
            "g1" => point_cases::<RawFq>(op, random, &mut rng),
            "g2" => point_cases::<RawFq2>(op, random, &mut rng),
            _ => panic!("probe family {fam}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle's shapes agree with the probe table, so a harness can trust `n * words`.
    #[test]
    fn every_probe_has_well_formed_cases() {
        for p in PROBES {
            for c in cases(p, 8, 1) {
                assert_eq!(c.a.len(), c.n * p.a.words(), "{}", p.name);
                assert_eq!(c.b.len(), c.n * p.b.words(), "{}", p.name);
                assert_eq!(c.want.len(), c.n * p.out.words(), "{}", p.name);
            }
        }
    }

    /// The `vm` probes spell the kinds as `P.z & 2u` and `1u`.
    #[test]
    fn the_vm_probes_mask_to_the_right_kinds() {
        use super::super::{PT_ADD, PT_DBL, PT_MADD};
        assert_eq!((PT_ADD & 2, PT_DBL & 2, PT_MADD), (PT_ADD, PT_DBL, 1));
    }

    #[test]
    fn every_dialect_emits_every_entry_point_once() {
        for d in [Dialect::Msl, Dialect::Cuda, Dialect::Wgsl] {
            for style in [
                super::super::PointStyle::Straight,
                super::super::PointStyle::Microcoded,
            ] {
                let o = Options {
                    point_style: style,
                    ..Options::default_for(d)
                };
                let src = module(d, &o);
                for name in PROBES
                    .iter()
                    .map(|p| p.name)
                    .chain(BENCHES.iter().map(|b| b.name))
                {
                    let decl = match d {
                        Dialect::Msl => format!("kernel void {name}("),
                        Dialect::Cuda => format!("__global__ void {name}("),
                        Dialect::Wgsl => format!("fn {name}("),
                    };
                    assert_eq!(src.matches(&decl).count(), 1, "{d:?} {name}");
                }
                assert!(src.contains(&o.tag()));
            }
        }
    }

    /// The microcoded form holds exactly one `bls_fq_mul` call site per group VM, which is
    /// the property the WebKit rule needs; the straight form holds one per product.
    #[test]
    fn the_microcoded_vm_has_one_multiply_site() {
        for d in [Dialect::Msl, Dialect::Cuda, Dialect::Wgsl] {
            let o = Options {
                point_style: super::super::PointStyle::Microcoded,
                fq2_one_site: true,
                fq_mul_rolled: true,
                ..Options::default_for(d)
            };
            for g in [super::super::Group::G1, super::super::Group::G2] {
                let src = super::super::curve(d, &o, g);
                let vm = &src[src.find(&format!("{}_vm(", g.lo())).unwrap()..];
                let vm = &vm[..vm.find("\n}\n").unwrap()];
                assert_eq!(vm.matches("bls_fq_mul(").count(), 1, "{d:?} {g:?}");
                assert_eq!(src.matches("bls_fq_mul(").count(), 1, "{d:?} {g:?}");
            }
            let f = super::super::field(d, &o);
            let m = &f[f.find("bls_fq2_mul(").unwrap()..];
            let m = &m[..m.find("\n}\n").unwrap()];
            assert_eq!(m.matches("bls_fq_mul(").count(), 1, "{d:?} fq2 one site");
        }
    }
}
