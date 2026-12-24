//! One Rust emitter for BLS12-381 field and curve code in three dialects: MSL, CUDA C and
//! WGSL.
//!
//! # Why here, and why one emitter
//!
//! It lives in `snarkrs-gpu-layout` because that is already the crate all three backends
//! (and the wasm build) depend on, and it is where the constants are: the emitted text reads
//! [`super::FQ_MODULUS`] and friends directly, so no kernel source carries a retyped modulus
//! and nothing needs a grep-sync test. It adds no dependency (string formatting only) and no
//! new crate to publish.
//!
//! One emitter rather than three hand-written preludes, because a 12-limb CIOS unrolled by
//! hand three times is 3 x ~600 lines of carry chains to get wrong independently, and because
//! straight-line code is mandatory on two of the three targets (BN254's WGSL measured a
//! loop-indexed limb array at 3.8x slower on Apple; the Metal compiler is not trusted to
//! unroll a 144-product nest either). The dialects differ in a handful of places only, all in
//! [`Dialect`]: declarations, function heads, `select`, and the 32x32 product. MSL and CUDA
//! widen to a 64-bit accumulator at the multiply site (the measured BN254 Metal winner, and
//! what nvcc contracts to `mad.wide.u32`); WGSL has no 64-bit type and emulates the product
//! with four 16x16 multiplies, as `snarkrs-wgpu`'s BN254 generator does.
//!
//! # What is emitted
//!
//! [`field`]: types `BlsFq` (12 x u32), `BlsFr` (8 x u32), `BlsFq2`, and for each of `bls_fq`,
//! `bls_fr`: `zero one is_zero eq add sub neg dbl mul sqr to_mont from_mont`; for `bls_fq2`:
//! `zero one is_zero eq add sub neg dbl conj mul sqr`. Every value is a canonical Montgomery
//! representative in and out, so results are bit-equal to ark and to the CPU raw layer.
//!
//! [`curve`]: per group (`bls_g1`, `bls_g2`) the affine and XYZZ structs and `zero is_zero
//! aff_is_inf from_affine neg add madd dbl vm`. The formulas are the CPU's
//! (`snarkrs_field::bls12_381::point`): add-2008-s, madd-2008-s, dbl-2008-s-1, mdbl-2008-s,
//! `a = 0`, and both XYZZ results are bit-equal to the CPU's, not merely the same point.
//! They are written once, in [`point`], as a program over `Fq` values that two back ends
//! lower: [`PointStyle::Straight`] (SSA, one call per product) and
//! [`PointStyle::Microcoded`] (a table-driven loop with exactly one `bls_fq_mul` call site
//! for every point operation of the group, G2's `Fq2` products lowered to `Fq` ones).
//!
//! [`complete::emit`]: per group, projective points and the complete formulas (no identity
//! or doubling case), for constant-work kernels. Not part of [`prelude`].
//!
//! # The WebKit / Apple rule, and the knobs
//!
//! WebKit 323560 and the earlier device loss both came from several inlined point-op call
//! sites over a 256-byte struct in one kernel; BLS G1 XYZZ is 192 bytes and G2 384. So the
//! WGSL default is microcoded, and `bls_gN_vm(kind, a, b)` runs add, mixed add and doubling
//! through that one site: a kernel needing more than one point operation calls `vm` from one
//! site with a run-time `kind` ([`PT_ADD`], [`PT_MADD`], [`PT_DBL`]) rather than calling
//! two wrappers. The wrappers each inline a whole VM.
//!
//! [`Options`] carries the spellings as knobs from the start, read from the environment on
//! native (`G16_BLS_POINT_STYLE=straight|vm`, `G16_BLS_FQ2_MUL=inline|site`) and set directly
//! by a browser, and [`Options::tag`] is written into every emitted header so a dumped
//! shader says what it is.

use std::fmt::Write as _;

use super::{pow2_mod, FQ_LIMBS, FQ_MODULUS, FQ_N0, FR_LIMBS, FR_MODULUS, FR_N0};

pub mod complete;
pub mod point;
pub mod probe;

pub use point::{vm_registers, Group, PT_ADD, PT_DBL, PT_MADD};

/// The three kernel languages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dialect {
    /// Metal Shading Language, compiled at run time by `newLibraryWithSource`.
    Msl,
    /// CUDA C++, compiled at run time by NVRTC.
    Cuda,
    /// WGSL, for wgpu natively and WebGPU in browsers.
    Wgsl,
}

/// How a point formula is spelled. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointStyle {
    /// Straight-line SSA, every product its own call.
    Straight,
    /// A table of `(op, dst, lhs, rhs)` rows over a register file, one call site per field
    /// operation for the whole group.
    Microcoded,
}

/// Generation knobs. Every emitted source records them in its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    pub point_style: PointStyle,
    /// `bls_fq2_mul` and `bls_fq2_sqr` run their `Fq` products through one call site in a
    /// loop rather than inline. BN254's WGSL measured 4.3x per product for three inlined
    /// `fq_mul` copies in one function against one.
    pub fq2_one_site: bool,
    /// `bls_fq_mul` runs its 12 outer CIOS words as a loop (each word's 24 products still
    /// straight-line with literal limb indices) instead of fully unrolled.
    ///
    /// Measured on the M2 Max, 2^18 threads of dependent chains: on WGSL the unrolled Fq
    /// multiply runs at 230 to 260 M/s and the rolled one at 880 to 930 (G1 madd 18 -> 73
    /// M/s), a code-size cliff the 8-limb Fr does not hit (rolling Fr changes nothing). On MSL
    /// rolled is 10% slower in a bare Fq chain but equal or faster inside madd (G1 152 -> 157,
    /// G2 41 -> 43 M/s) with a fraction of the code, and Fq is only ever used inside point
    /// code, so both default to rolled. CUDA is unmeasured and stays unrolled.
    pub fq_mul_rolled: bool,
    /// WGSL only: `bls_fq_mul` and `bls_fr_mul` run on 16-bit limbs, each 16 x 16 product
    /// split into its halves and summed into 32-bit columns with no carry until the end,
    /// instead of CIOS over 32-bit words whose every product and carry is emulated.
    /// `fq_mul_rolled` then rolls the 24 limbs of `b`.
    ///
    /// The 16 x 16 multiplies are as many (1,176 an Fq product against 1,164, 528 an Fr one
    /// against 520); what goes is the compare and select of every emulated carry. Measured on the M2 Max
    /// through naga, 2^18 threads of dependent chains: Fr 1,690 to 2,620 M/s, Fq 955 to
    /// 1,025, G1 madd 79 to 84, G2 madd 24.7 to 27.
    pub wgsl_split16: bool,
    /// WGSL only: the microcoded VM's register file is a module-scope `var<private>` and not
    /// a local of `bls_gN_vm`.
    ///
    /// Tint clamps every run-time index into a local array, and Apple's compiler then runs
    /// a write to a clamped index of the 22-register G2 file at about 0.65 ns where an
    /// unclamped one (naga's, or Chrome with `disable_robustness`) is 0.1. A private file is
    /// clamped as well and costs nothing. Chrome 159 on the M2 Max, 2^18 chains: G2 madd
    /// 11.7 to 26.7 M/s, G1 madd level at 101. Through naga the private file is the slower
    /// one (G2 madd 27.7 to 26.7, a proof 4 to 7% longer), so only a wasm build defaults to
    /// it.
    pub wgsl_private_regs: bool,
}

impl Options {
    /// The shipping defaults: microcoded points and one-site `Fq2` on WGSL, straight code on
    /// MSL and CUDA; a rolled Fq multiply on WGSL and MSL; 16-bit limbs on WGSL, and in a
    /// browser the VM's private register file.
    pub const fn default_for(d: Dialect) -> Self {
        match d {
            Dialect::Wgsl => Self {
                point_style: PointStyle::Microcoded,
                fq2_one_site: true,
                fq_mul_rolled: true,
                wgsl_split16: true,
                wgsl_private_regs: cfg!(target_arch = "wasm32"),
            },
            Dialect::Msl => Self {
                point_style: PointStyle::Straight,
                fq2_one_site: false,
                fq_mul_rolled: true,
                wgsl_split16: false,
                wgsl_private_regs: false,
            },
            Dialect::Cuda => Self {
                point_style: PointStyle::Straight,
                fq2_one_site: false,
                fq_mul_rolled: false,
                wgsl_split16: false,
                wgsl_private_regs: false,
            },
        }
    }

    /// [`Self::default_for`] with `G16_BLS_POINT_STYLE`, `G16_BLS_FQ2_MUL`, `G16_BLS_FQ_MUL`,
    /// `G16_BLS_WGSL_MUL` and `G16_BLS_WGSL_REGS` applied on native targets.
    ///
    /// # Panics
    ///
    /// On a value it does not know, so a typo fails rather than silently running the default.
    pub fn from_env(d: Dialect) -> Self {
        #[allow(unused_mut)]
        let mut o = Self::default_for(d);
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Ok(v) = std::env::var("G16_BLS_POINT_STYLE") {
                o.point_style = match v.as_str() {
                    "straight" => PointStyle::Straight,
                    "vm" => PointStyle::Microcoded,
                    _ => panic!("G16_BLS_POINT_STYLE={v}: expected straight or vm"),
                };
            }
            if let Ok(v) = std::env::var("G16_BLS_FQ2_MUL") {
                o.fq2_one_site = match v.as_str() {
                    "inline" => false,
                    "site" => true,
                    _ => panic!("G16_BLS_FQ2_MUL={v}: expected inline or site"),
                };
            }
            if let Ok(v) = std::env::var("G16_BLS_FQ_MUL") {
                o.fq_mul_rolled = match v.as_str() {
                    "unrolled" => false,
                    "rolled" => true,
                    _ => panic!("G16_BLS_FQ_MUL={v}: expected unrolled or rolled"),
                };
            }
            if let Ok(v) = std::env::var("G16_BLS_WGSL_MUL") {
                o.wgsl_split16 = match v.as_str() {
                    "cios" => false,
                    "split16" => d == Dialect::Wgsl,
                    _ => panic!("G16_BLS_WGSL_MUL={v}: expected cios or split16"),
                };
            }
            if let Ok(v) = std::env::var("G16_BLS_WGSL_REGS") {
                o.wgsl_private_regs = match v.as_str() {
                    "local" => false,
                    "private" => d == Dialect::Wgsl,
                    _ => panic!("G16_BLS_WGSL_REGS={v}: expected local or private"),
                };
            }
        }
        o
    }

    /// A short label, `points=vm fq2=site fqmul=rolled`, with ` limbs=16` after it under
    /// [`Self::wgsl_split16`] and ` regs=private` under [`Self::wgsl_private_regs`].
    pub fn tag(&self) -> String {
        format!(
            "points={} fq2={} fqmul={}{}{}",
            match self.point_style {
                PointStyle::Straight => "straight",
                PointStyle::Microcoded => "vm",
            },
            if self.fq2_one_site { "site" } else { "inline" },
            if self.fq_mul_rolled {
                "rolled"
            } else {
                "unrolled"
            },
            if self.wgsl_split16 { " limbs=16" } else { "" },
            if self.wgsl_private_regs {
                " regs=private"
            } else {
                ""
            }
        )
    }
}

// ---------------------------------------------------------------------------
// Dialect surface
// ---------------------------------------------------------------------------

impl Dialect {
    pub(crate) fn u32(self) -> &'static str {
        match self {
            Self::Msl => "uint",
            Self::Cuda => "unsigned int",
            Self::Wgsl => "u32",
        }
    }

    fn u64(self) -> &'static str {
        match self {
            Self::Msl => "ulong",
            Self::Cuda => "unsigned long long",
            Self::Wgsl => unreachable!("WGSL has no 64-bit integer"),
        }
    }

    /// `c ? t : f`.
    pub(crate) fn sel(self, f: &str, t: &str, c: &str) -> String {
        match self {
            Self::Msl | Self::Wgsl => format!("select({f}, {t}, {c})"),
            Self::Cuda => format!("(({c}) ? ({t}) : ({f}))"),
        }
    }

    /// Function head through the opening brace. `params` are `(type, name)`.
    pub(crate) fn func(self, ret: &str, name: &str, params: &[(&str, &str)]) -> String {
        match self {
            Self::Msl | Self::Cuda => {
                let p = params
                    .iter()
                    .map(|(t, n)| format!("{t} {n}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let q = if self == Self::Msl {
                    "inline"
                } else {
                    "__device__ __forceinline__"
                };
                format!("{q} {ret} {name}({p}) {{")
            }
            Self::Wgsl => {
                let p = params
                    .iter()
                    .map(|(t, n)| format!("{n}: {t}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("fn {name}({p}) -> {ret} {{")
            }
        }
    }

    /// A mutable local, initialised.
    pub(crate) fn var(self, ty: &str, name: &str, init: &str) -> String {
        match self {
            Self::Msl | Self::Cuda => format!("{ty} {name} = {init};"),
            Self::Wgsl => format!("var {name}: {ty} = {init};"),
        }
    }

    /// An immutable local.
    pub(crate) fn let_(self, ty: &str, name: &str, init: &str) -> String {
        match self {
            Self::Msl | Self::Cuda => format!("{ty} {name} = {init};"),
            Self::Wgsl => format!("let {name}: {ty} = {init};"),
        }
    }

    /// An uninitialised local of a struct type, filled by field stores.
    pub(crate) fn decl(self, ty: &str, name: &str) -> String {
        match self {
            Self::Msl | Self::Cuda => format!("{ty} {name};"),
            Self::Wgsl => format!("var {name}: {ty};"),
        }
    }

    /// A local array.
    pub(crate) fn array(self, ty: &str, name: &str, n: usize) -> String {
        match self {
            Self::Msl | Self::Cuda => format!("{ty} {name}[{n}];"),
            Self::Wgsl => format!("var {name}: array<{ty}, {n}>;"),
        }
    }

    /// `for (i = 0; i < n; i++) {`.
    pub(crate) fn for_(self, i: &str, n: &str) -> String {
        match self {
            Self::Msl => format!("for (uint {i} = 0u; {i} < {n}; {i}++) {{"),
            Self::Cuda => format!("for (unsigned int {i} = 0u; {i} < {n}; {i}++) {{"),
            Self::Wgsl => format!("for (var {i} = 0u; {i} < {n}; {i} = {i} + 1u) {{"),
        }
    }

    /// An endless loop, left by `break` or `return`.
    pub(crate) fn loop_(self) -> &'static str {
        match self {
            Self::Msl | Self::Cuda => "while (true) {",
            Self::Wgsl => "loop {",
        }
    }

    /// A module-scope constant table of words.
    pub(crate) fn table(self, name: &str, words: &[u32]) -> String {
        let body = words
            .chunks(6)
            .map(|c| {
                c.iter()
                    .map(|w| format!("0x{w:08x}u"))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .collect::<Vec<_>>()
            .join(",\n    ");
        let n = words.len();
        match self {
            Self::Msl => format!("constant uint {name}[{n}] = {{\n    {body}\n}};\n"),
            Self::Cuda => {
                format!("__constant__ unsigned int {name}[{n}] = {{\n    {body}\n}};\n")
            }
            Self::Wgsl => format!("const {name} = array<u32, {n}>(\n    {body}\n);\n"),
        }
    }

    /// `struct name { fields }`, with a size assertion where the language has one.
    pub(crate) fn struct_(self, name: &str, fields: &[(&str, &str)], bytes: usize) -> String {
        let mut s = String::new();
        match self {
            Self::Msl | Self::Cuda => {
                writeln!(s, "struct {name} {{").unwrap();
                for (t, n) in fields {
                    // `uint v[12]` is spelled as a type with a suffix in C.
                    if let Some((base, len)) = t.split_once('[') {
                        writeln!(s, "    {base} {n}[{len};").unwrap();
                    } else {
                        writeln!(s, "    {t} {n};").unwrap();
                    }
                }
                writeln!(s, "}};").unwrap();
                writeln!(
                    s,
                    "static_assert(sizeof({name}) == {bytes}, \"{name} must be {bytes} bytes\");"
                )
                .unwrap();
            }
            Self::Wgsl => {
                let f = fields
                    .iter()
                    .map(|(t, n)| {
                        if let Some((_, len)) = t.split_once('[') {
                            format!("{n}: array<u32, {}>", len.trim_end_matches(']'))
                        } else {
                            format!("{n}: {t}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(s, "// {bytes} bytes").unwrap();
                writeln!(s, "struct {name} {{ {f} }}").unwrap();
            }
        }
        s
    }

    /// `(hi : lo) = a * b + x + y`, all 32-bit, which cannot overflow 64 bits. `lo` may be
    /// `None` when only the high word is wanted, and `x` / `y` may be absent. Every name is a
    /// mutable `u32` already in scope; reads happen before writes, so `lo` may alias `x` and
    /// `hi` may alias `y`.
    fn mac(
        self,
        lo: Option<&str>,
        hi: &str,
        a: &str,
        b: &str,
        x: Option<&str>,
        y: Option<&str>,
    ) -> String {
        match self {
            Self::Msl | Self::Cuda => {
                let (u, w) = (self.u32(), self.u64());
                let mut e = format!("({w})({a}) * ({w})({b})");
                for t in [x, y].into_iter().flatten() {
                    e += &format!(" + ({w})({t})");
                }
                let lo = lo.map(|l| format!(" {l} = ({u})p_;")).unwrap_or_default();
                format!("{{ {w} p_ = {e};{lo} {hi} = ({u})(p_ >> 32); }}")
            }
            Self::Wgsl => {
                // `let`s only, as the BN254 generator writes it.
                let mut s = format!("{{ let p_ = bls_mul64({a}, {b});");
                let mut cur = "p_.x".to_string();
                let mut carries = String::new();
                for (k, t) in [x, y].into_iter().flatten().enumerate() {
                    s += &format!(
                        " let s{k}_ = {cur} + {t}; let c{k}_ = select(0u, 1u, s{k}_ < {cur});"
                    );
                    cur = format!("s{k}_");
                    carries += &format!(" + c{k}_");
                }
                if let Some(l) = lo {
                    s += &format!(" {l} = {cur};");
                }
                s += &format!(" {hi} = p_.y{carries}; }}");
                s
            }
        }
    }

    /// `s = x + y + c`, `c` the carry in and out.
    fn adc(self, s: &str, c: &str, x: &str, y: &str) -> String {
        match self {
            Self::Msl | Self::Cuda => {
                let (u, w) = (self.u32(), self.u64());
                format!(
                    "{{ {w} t_ = ({w})({x}) + ({w})({y}) + ({w})({c}); {s} = ({u})t_; {c} = ({u})(t_ >> 32); }}"
                )
            }
            Self::Wgsl => format!(
                "{{ let x_ = {x} + {y}; let s_ = x_ + {c}; {c} = select(0u, 1u, x_ < {x}) + select(0u, 1u, s_ < x_); {s} = s_; }}"
            ),
        }
    }

    /// `d = x - y - b`, `b` the borrow in and out.
    fn sbb(self, d: &str, b: &str, x: &str, y: &str) -> String {
        match self {
            Self::Msl | Self::Cuda => {
                let (u, w) = (self.u32(), self.u64());
                format!(
                    "{{ {w} t_ = ({w})({x}) - ({w})({y}) - ({w})({b}); {d} = ({u})t_; {b} = ({u})(t_ >> 63); }}"
                )
            }
            Self::Wgsl => format!(
                "{{ let e_ = {x} - {y}; let d_ = e_ - {b}; {b} = select(0u, 1u, {x} < {y}) + select(0u, 1u, e_ < {b}); {d} = d_; }}"
            ),
        }
    }
}

/// `0x...u`.
pub(crate) fn lit(w: u32) -> String {
    format!("0x{w:08x}u")
}

/// The exact 32x32 -> 64 product WGSL lacks, low word in `.x`. The BN254 generator's
/// `mul64` under a BLS name, so the two preludes can share a module. The high word has zero
/// headroom: `(2^16-1)^2 + 2 (2^16-2) + 2 = 2^32 - 1`.
const WGSL_MUL64: &str = "
fn bls_mul64(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return vec2<u32>((mid << 16u) | (p00 & 0xffffu),
                     p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}
";

// ---------------------------------------------------------------------------
// Prime fields
// ---------------------------------------------------------------------------

/// One prime field as the emitter needs it.
struct Prime {
    /// Function prefix, `bls_fq`.
    lo: &'static str,
    /// Struct name, `BlsFq`.
    ty: &'static str,
    m: &'static [u32],
    n0: u32,
}

const FQ: Prime = Prime {
    lo: "bls_fq",
    ty: "BlsFq",
    m: &FQ_MODULUS,
    n0: FQ_N0,
};

const FR: Prime = Prime {
    lo: "bls_fr",
    ty: "BlsFr",
    m: &FR_MODULUS,
    n0: FR_N0,
};

/// Header comment, then the language preamble.
fn header(d: Dialect, o: &Options, what: &str) -> String {
    let mut s = format!(
        "// {what}: BLS12-381, generated by snarkrs-gpu-layout::bls12_381::emit ({d:?}, {}).\n\
         // Constants come from snarkrs-gpu-layout; do not edit by hand.\n",
        o.tag()
    );
    if d == Dialect::Msl {
        s.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
    }
    s
}

/// The field prelude: `BlsFq`, `BlsFr`, `BlsFq2` and their operations.
pub fn field(d: Dialect, o: &Options) -> String {
    let mut s = header(d, o, "field prelude");
    let (l12, l8) = (format!("{}[12]", d.u32()), format!("{}[8]", d.u32()));
    s.push_str(&d.struct_("BlsFq", &[(&l12, "v")], 48));
    s.push_str(&d.struct_("BlsFr", &[(&l8, "v")], 32));
    s.push_str(&d.struct_("BlsFq2", &[("BlsFq", "c0"), ("BlsFq", "c1")], 96));
    let split16 = d == Dialect::Wgsl && o.wgsl_split16;
    if d == Dialect::Wgsl && !split16 {
        s.push_str(WGSL_MUL64);
    }
    s.push_str(&FQ.ops(d, o.fq_mul_rolled, split16));
    s.push_str(&FR.ops(d, false, split16));
    s.push_str(&fq2(d, o));
    s
}

/// The curve prelude for one group. Needs [`field`] in front of it.
pub fn curve(d: Dialect, o: &Options, g: Group) -> String {
    point::emit(d, o, g)
}

/// [`field`], then both groups: everything a BLS kernel source starts with.
pub fn prelude(d: Dialect, o: &Options) -> String {
    let mut s = field(d, o);
    s.push_str(&curve(d, o, Group::G1));
    s.push_str(&curve(d, o, Group::G2));
    s
}

impl Prime {
    fn n(&self) -> usize {
        self.m.len()
    }

    /// A function body's `r` built from limb expressions, then returned.
    fn ret_limbs(&self, d: Dialect, s: &mut String, limbs: &[String]) {
        writeln!(s, "    {}", d.decl(self.ty, "r")).unwrap();
        for (j, e) in limbs.iter().enumerate() {
            writeln!(s, "    r.v[{j}] = {e};").unwrap();
        }
        writeln!(s, "    return r;\n}}").unwrap();
    }

    fn constant(&self, d: Dialect, s: &mut String, name: &str, limbs: &[u32]) {
        writeln!(s, "{}", d.func(self.ty, name, &[])).unwrap();
        let l: Vec<String> = limbs.iter().map(|w| lit(*w)).collect();
        self.ret_limbs(d, s, &l);
    }

    /// `bls_fN_mul` in WGSL on 16-bit limbs: the same no-final-carry Montgomery product as
    /// the CIOS in [`Self::ops`] at half the word, so the same canonical result. Per limb
    /// `b_i`, with `t` the 2n columns:
    ///   p_j = a_j b_i;  m = (t_0 + lo p_0) n0 mod 2^16;  g_j = m q_j
    ///   t_(j-1) = t_j + lo p_j + lo g_j + hi p_(j-1) + hi g_(j-1)
    /// A column takes four halves a limb, so it stays under 2n 2^18 and no carry is looked
    /// at until the one pass at the end; the trial subtraction borrows by the sign bit.
    /// Nothing here compares, and the only select is the last one.
    fn mul_split16(&self, s: &mut String, rolled: bool) {
        let (n, lo, ty) = (self.n(), self.lo, self.ty);
        let l = 2 * n;
        let half = |x: &str, k: usize| {
            if k.is_multiple_of(2) {
                format!("{x}.v[{}] & 0xffffu", k / 2)
            } else {
                format!("{x}.v[{}] >> 16u", k / 2)
            }
        };
        let q: Vec<u32> = (0..l)
            .map(|k| (self.m[k / 2] >> (16 * (k % 2))) & 0xffff)
            .collect();
        writeln!(s, "fn {lo}_mul(a: {ty}, b: {ty}) -> {ty} {{").unwrap();
        for k in 0..l {
            writeln!(s, "    let a{k} = {};", half("a", k)).unwrap();
        }
        for k in 0..l {
            writeln!(s, "    var t{k} = 0u;").unwrap();
        }
        // One limb of b. The names are block-scoped, so the block repeats as it is.
        let limb = |s: &mut String, bi: &str, ind: &str| {
            writeln!(s, "{ind}{{").unwrap();
            writeln!(s, "{ind}    let bi = {bi};").unwrap();
            writeln!(s, "{ind}    let p0 = a0 * bi;").unwrap();
            writeln!(s, "{ind}    let s0 = t0 + (p0 & 0xffffu);").unwrap();
            writeln!(
                s,
                "{ind}    let m = (s0 * 0x{:04x}u) & 0xffffu;",
                self.n0 & 0xffff
            )
            .unwrap();
            writeln!(s, "{ind}    let g0 = m * 0x{:04x}u;", q[0]).unwrap();
            for (j, qj) in q.iter().enumerate().skip(1) {
                writeln!(
                    s,
                    "{ind}    let p{j} = a{j} * bi; let g{j} = m * 0x{qj:04x}u;"
                )
                .unwrap();
                let carry = if j == 1 {
                    " + ((s0 + (g0 & 0xffffu)) >> 16u)"
                } else {
                    ""
                };
                writeln!(
                    s,
                    "{ind}    t{} = t{j} + (p{j} & 0xffffu) + (g{j} & 0xffffu) + (p{} >> 16u) + (g{} >> 16u){carry};",
                    j - 1,
                    j - 1,
                    j - 1
                )
                .unwrap();
            }
            writeln!(
                s,
                "{ind}    t{} = (p{} >> 16u) + (g{} >> 16u);\n{ind}}}",
                l - 1,
                l - 1,
                l - 1
            )
            .unwrap();
        };
        if rolled {
            // The loop index only picks b's limb, from memory as WGSL has it.
            writeln!(s, "    var bl: array<u32, {l}>;").unwrap();
            for k in 0..l {
                writeln!(s, "    bl[{k}] = {};", half("b", k)).unwrap();
            }
            writeln!(s, "    for (var i = 0u; i < {l}u; i = i + 1u) {{").unwrap();
            limb(s, "bl[i]", "        ");
            writeln!(s, "    }}").unwrap();
        } else {
            for i in 0..l {
                writeln!(s, "    // limb {i}").unwrap();
                limb(s, &half("b", i), "    ");
            }
        }
        // The columns to 16-bit limbs r, then x = r - q with the borrow in bit 31.
        writeln!(s, "    let r0 = t0 & 0xffffu;").unwrap();
        for k in 1..l {
            let prev = if k == 1 {
                "t0".to_string()
            } else {
                format!("u{}", k - 1)
            };
            writeln!(
                s,
                "    let u{k} = t{k} + ({prev} >> 16u); let r{k} = u{k} & 0xffffu;"
            )
            .unwrap();
        }
        for (k, qk) in q.iter().enumerate() {
            let bw = if k == 0 {
                String::new()
            } else {
                format!(" - (x{} >> 31u)", k - 1)
            };
            writeln!(s, "    let x{k} = r{k} - 0x{qk:04x}u{bw};").unwrap();
        }
        writeln!(s, "    let take = (x{} >> 31u) == 0u;", l - 1).unwrap();
        let limbs: Vec<String> = (0..n)
            .map(|j| {
                let (e, o) = (2 * j, 2 * j + 1);
                format!("select(r{e} | (r{o} << 16u), (x{e} & 0xffffu) | (x{o} << 16u), take)")
            })
            .collect();
        self.ret_limbs(Dialect::Wgsl, s, &limbs);
    }

    fn ops(&self, d: Dialect, rolled: bool, split16: bool) -> String {
        let (n, lo, ty) = (self.n(), self.lo, self.ty);
        // The no-final-carry CIOS below and the single correction in add both need the top
        // word under 2^31 - 1 (gnark-crypto's condition): q has 0x1a0111ea, r 0x73eda753.
        assert!(self.m[n - 1] < 0x7fff_fffe, "{lo}: modulus too wide");
        assert_eq!(self.m[0].wrapping_mul(self.n0), u32::MAX, "{lo}: n0");
        let u = d.u32();
        let mut s = format!(
            "\n// ---- {ty}: {n} x 32-bit limbs, Montgomery, R = 2^{} ----\n",
            32 * n
        );

        let zero = vec![0u32; n];
        let mut std_one = vec![0u32; n];
        std_one[0] = 1;
        let (r, r2) = match n {
            FQ_LIMBS => {
                let m: [u32; FQ_LIMBS] = self.m.try_into().unwrap();
                (pow2_mod(&m, 384).to_vec(), pow2_mod(&m, 768).to_vec())
            }
            FR_LIMBS => {
                let m: [u32; FR_LIMBS] = self.m.try_into().unwrap();
                (pow2_mod(&m, 256).to_vec(), pow2_mod(&m, 512).to_vec())
            }
            _ => unreachable!(),
        };
        self.constant(d, &mut s, &format!("{lo}_zero"), &zero);
        self.constant(d, &mut s, &format!("{lo}_one"), &r);
        self.constant(d, &mut s, &format!("{lo}_r2"), &r2);
        self.constant(d, &mut s, &format!("{lo}_std_one"), &std_one);

        let ors = (0..n)
            .map(|j| format!("a.v[{j}]"))
            .collect::<Vec<_>>()
            .join(" | ");
        writeln!(
            s,
            "{}\n    return ({ors}) == 0u;\n}}",
            d.func("bool", &format!("{lo}_is_zero"), &[(ty, "a")])
        )
        .unwrap();
        let xors = (0..n)
            .map(|j| format!("(a.v[{j}] ^ b.v[{j}])"))
            .collect::<Vec<_>>()
            .join(" | ");
        writeln!(
            s,
            "{}\n    return ({xors}) == 0u;\n}}",
            d.func("bool", &format!("{lo}_eq"), &[(ty, "a"), (ty, "b")])
        )
        .unwrap();

        // add: a + b < 2m < 2^(32n), so there is no carry out of the top word; one trial
        // subtraction, taken when it does not borrow (`>=`, not `>`).
        writeln!(
            s,
            "{}",
            d.func(ty, &format!("{lo}_add"), &[(ty, "a"), (ty, "b")])
        )
        .unwrap();
        writeln!(s, "    {}", d.var(u, "c", "0u")).unwrap();
        writeln!(s, "    {}", d.var(u, "bw", "0u")).unwrap();
        for j in 0..n {
            writeln!(
                s,
                "    {} {}",
                d.var(u, &format!("s{j}"), "0u"),
                d.var(u, &format!("d{j}"), "0u")
            )
            .unwrap();
        }
        for j in 0..n {
            writeln!(
                s,
                "    {}",
                d.adc(
                    &format!("s{j}"),
                    "c",
                    &format!("a.v[{j}]"),
                    &format!("b.v[{j}]")
                )
            )
            .unwrap();
        }
        for (j, &mj) in self.m.iter().enumerate() {
            writeln!(
                s,
                "    {}",
                d.sbb(&format!("d{j}"), "bw", &format!("s{j}"), &lit(mj))
            )
            .unwrap();
        }
        writeln!(s, "    {}", d.let_("bool", "take", "bw == 0u")).unwrap();
        let limbs: Vec<String> = (0..n)
            .map(|j| d.sel(&format!("s{j}"), &format!("d{j}"), "take"))
            .collect();
        self.ret_limbs(d, &mut s, &limbs);

        // sub: borrow out means a < b, so add m back, masked rather than branched.
        writeln!(
            s,
            "{}",
            d.func(ty, &format!("{lo}_sub"), &[(ty, "a"), (ty, "b")])
        )
        .unwrap();
        writeln!(s, "    {}", d.var(u, "bw", "0u")).unwrap();
        writeln!(s, "    {}", d.var(u, "c", "0u")).unwrap();
        for j in 0..n {
            writeln!(
                s,
                "    {} {}",
                d.var(u, &format!("d{j}"), "0u"),
                d.var(u, &format!("s{j}"), "0u")
            )
            .unwrap();
        }
        for j in 0..n {
            writeln!(
                s,
                "    {}",
                d.sbb(
                    &format!("d{j}"),
                    "bw",
                    &format!("a.v[{j}]"),
                    &format!("b.v[{j}]")
                )
            )
            .unwrap();
        }
        writeln!(s, "    {}", d.let_(u, "mask", "0u - bw")).unwrap();
        for (j, &mj) in self.m.iter().enumerate() {
            writeln!(
                s,
                "    {}",
                d.adc(
                    &format!("s{j}"),
                    "c",
                    &format!("d{j}"),
                    &format!("({} & mask)", lit(mj))
                )
            )
            .unwrap();
        }
        let limbs: Vec<String> = (0..n).map(|j| format!("s{j}")).collect();
        self.ret_limbs(d, &mut s, &limbs);

        if split16 {
            self.mul_split16(&mut s, rolled);
        } else {
            // mul: no-final-carry CIOS (gnark-crypto; the CPU raw layer's algorithm at 32-bit
            // words). Per outer word i:
            //   (A, t0) = t0 + a0 b_i;  m = t0 n0;  (C, _) = t0 + m q0
            //   (A, tj) = tj + aj b_i + A;  (C, t(j-1)) = tj + m qj + C   for j = 1..n-1
            //   t(n-1) = C + A
            // With q's top word below 2^31 - 1 the result stays below 2q in n words, so one
            // conditional subtraction lands in [0, q). Every limb is a named scalar with literal
            // indices: indexing a limb array by a loop variable is the WGSL cliff.
            writeln!(
                s,
                "{}",
                d.func(ty, &format!("{lo}_mul"), &[(ty, "a"), (ty, "b")])
            )
            .unwrap();
            for j in 0..n {
                writeln!(s, "    {}", d.var(u, &format!("t{j}"), "0u")).unwrap();
            }
            writeln!(s, "    {}", d.var(u, "A", "0u")).unwrap();
            writeln!(s, "    {}", d.var(u, "C", "0u")).unwrap();
            writeln!(s, "    {}", d.var(u, "m", "0u")).unwrap();
            // One outer word: `bi` is that word of b.
            let word = |s: &mut String, bi: &str, ind: &str| {
                writeln!(
                    s,
                    "{ind}{}",
                    d.mac(Some("t0"), "A", "a.v[0]", bi, Some("t0"), None)
                )
                .unwrap();
                writeln!(s, "{ind}m = t0 * {};", lit(self.n0)).unwrap();
                writeln!(
                    s,
                    "{ind}{}",
                    d.mac(None, "C", "m", &lit(self.m[0]), Some("t0"), None)
                )
                .unwrap();
                for (j, &mj) in self.m.iter().enumerate().skip(1) {
                    let tj = format!("t{j}");
                    let aj = format!("a.v[{j}]");
                    writeln!(
                        s,
                        "{ind}{}",
                        d.mac(Some(&tj), "A", &aj, bi, Some(&tj), Some("A"))
                    )
                    .unwrap();
                    let tp = format!("t{}", j - 1);
                    let mj = lit(mj);
                    writeln!(
                        s,
                        "{ind}{}",
                        d.mac(Some(&tp), "C", "m", &mj, Some(&tj), Some("C"))
                    )
                    .unwrap();
                }
                writeln!(s, "{ind}t{} = C + A;", n - 1).unwrap();
            };
            if rolled {
                // The loop index only picks b's word; every limb of a and t stays a literal.
                // WGSL can index an array by a run-time value only in memory, hence the copy.
                let bi = match d {
                    Dialect::Wgsl => {
                        writeln!(s, "    var bv: array<u32, {n}> = b.v;").unwrap();
                        "bv[i]"
                    }
                    Dialect::Msl => {
                        writeln!(s, "    #pragma clang loop unroll(disable)").unwrap();
                        "b.v[i]"
                    }
                    Dialect::Cuda => {
                        writeln!(s, "    #pragma unroll 1").unwrap();
                        "b.v[i]"
                    }
                };
                writeln!(s, "    {}", d.for_("i", &format!("{n}u"))).unwrap();
                word(&mut s, bi, "        ");
                writeln!(s, "    }}").unwrap();
            } else {
                for i in 0..n {
                    writeln!(s, "    // word {i}").unwrap();
                    word(&mut s, &format!("b.v[{i}]"), "    ");
                }
            }
            writeln!(s, "    {}", d.var(u, "bw", "0u")).unwrap();
            for j in 0..n {
                writeln!(s, "    {}", d.var(u, &format!("f{j}"), "0u")).unwrap();
            }
            for (j, &mj) in self.m.iter().enumerate() {
                writeln!(
                    s,
                    "    {}",
                    d.sbb(&format!("f{j}"), "bw", &format!("t{j}"), &lit(mj))
                )
                .unwrap();
            }
            writeln!(s, "    {}", d.let_("bool", "take", "bw == 0u")).unwrap();
            let limbs: Vec<String> = (0..n)
                .map(|j| d.sel(&format!("t{j}"), &format!("f{j}"), "take"))
                .collect();
            self.ret_limbs(d, &mut s, &limbs);
        }

        for (name, params, body) in [
            ("neg", vec![(ty, "a")], format!("{lo}_sub({lo}_zero(), a)")),
            ("dbl", vec![(ty, "a")], format!("{lo}_add(a, a)")),
            ("sqr", vec![(ty, "a")], format!("{lo}_mul(a, a)")),
            // A Montgomery product by 1 is the reduction out of Montgomery form, and by R^2
            // the lift into it.
            (
                "from_mont",
                vec![(ty, "a")],
                format!("{lo}_mul(a, {lo}_std_one())"),
            ),
            (
                "to_mont",
                vec![(ty, "a")],
                format!("{lo}_mul(a, {lo}_r2())"),
            ),
        ] {
            writeln!(
                s,
                "{}\n    return {body};\n}}",
                d.func(ty, &format!("{lo}_{name}"), &params)
            )
            .unwrap();
        }
        s
    }
}

/// `Fq2 = Fq[u]/(u^2 + 1)`, written over `bls_fq_*`. The formulas are the CPU `RawFq2`'s:
/// Karatsuba for the product (3 `Fq` products), `(a0 + a1)(a0 - a1) + 2 a0 a1 u` for the
/// square (2).
fn fq2(d: Dialect, o: &Options) -> String {
    let t = "BlsFq2";
    let f = "BlsFq";
    let mut s = String::from("\n// ---- BlsFq2 = BlsFq[u] / (u^2 + 1) ----\n");
    let pair = |c0: &str, c1: &str| -> String {
        format!(
            "    {}\n    r.c0 = {c0};\n    r.c1 = {c1};\n    return r;\n}}",
            d.decl(t, "r")
        )
    };
    // (name, params, c0, c1)
    type Row<'a> = (&'a str, Vec<(&'a str, &'a str)>, String, String);
    let simple: [Row; 7] = [
        (
            "zero",
            vec![],
            "bls_fq_zero()".into(),
            "bls_fq_zero()".into(),
        ),
        ("one", vec![], "bls_fq_one()".into(), "bls_fq_zero()".into()),
        (
            "add",
            vec![(t, "a"), (t, "b")],
            "bls_fq_add(a.c0, b.c0)".into(),
            "bls_fq_add(a.c1, b.c1)".into(),
        ),
        (
            "sub",
            vec![(t, "a"), (t, "b")],
            "bls_fq_sub(a.c0, b.c0)".into(),
            "bls_fq_sub(a.c1, b.c1)".into(),
        ),
        (
            "neg",
            vec![(t, "a")],
            "bls_fq_neg(a.c0)".into(),
            "bls_fq_neg(a.c1)".into(),
        ),
        (
            "dbl",
            vec![(t, "a")],
            "bls_fq_dbl(a.c0)".into(),
            "bls_fq_dbl(a.c1)".into(),
        ),
        (
            "conj",
            vec![(t, "a")],
            "a.c0".into(),
            "bls_fq_neg(a.c1)".into(),
        ),
    ];
    for (name, params, c0, c1) in simple {
        writeln!(
            s,
            "{}\n{}",
            d.func(t, &format!("bls_fq2_{name}"), &params),
            pair(&c0, &c1)
        )
        .unwrap();
    }
    writeln!(
        s,
        "{}\n    return bls_fq_is_zero(a.c0) && bls_fq_is_zero(a.c1);\n}}",
        d.func("bool", "bls_fq2_is_zero", &[(t, "a")])
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    return bls_fq_eq(a.c0, b.c0) && bls_fq_eq(a.c1, b.c1);\n}}",
        d.func("bool", "bls_fq2_eq", &[(t, "a"), (t, "b")])
    )
    .unwrap();

    if o.fq2_one_site {
        // The products go through one bls_fq_mul call site, picked by the loop step.
        writeln!(s, "{}", d.func(t, "bls_fq2_mul", &[(t, "a"), (t, "b")])).unwrap();
        for a in ["l", "q", "p"] {
            writeln!(s, "    {}", d.array(f, a, 3)).unwrap();
        }
        writeln!(
            s,
            "    l[0] = a.c0; l[1] = a.c1; l[2] = bls_fq_add(a.c0, a.c1);"
        )
        .unwrap();
        writeln!(
            s,
            "    q[0] = b.c0; q[1] = b.c1; q[2] = bls_fq_add(b.c0, b.c1);"
        )
        .unwrap();
        writeln!(
            s,
            "    {} p[k] = bls_fq_mul(l[k], q[k]); }}",
            d.for_("k", "3u")
        )
        .unwrap();
        writeln!(
            s,
            "{}",
            pair(
                "bls_fq_sub(p[0], p[1])",
                "bls_fq_sub(bls_fq_sub(p[2], p[0]), p[1])"
            )
        )
        .unwrap();
        writeln!(s, "{}", d.func(t, "bls_fq2_sqr", &[(t, "a")])).unwrap();
        for a in ["l", "q", "p"] {
            writeln!(s, "    {}", d.array(f, a, 2)).unwrap();
        }
        writeln!(s, "    l[0] = a.c0; l[1] = bls_fq_add(a.c0, a.c1);").unwrap();
        writeln!(s, "    q[0] = a.c1; q[1] = bls_fq_sub(a.c0, a.c1);").unwrap();
        writeln!(
            s,
            "    {} p[k] = bls_fq_mul(l[k], q[k]); }}",
            d.for_("k", "2u")
        )
        .unwrap();
        writeln!(s, "{}", pair("p[1]", "bls_fq_dbl(p[0])")).unwrap();
    } else {
        writeln!(s, "{}", d.func(t, "bls_fq2_mul", &[(t, "a"), (t, "b")])).unwrap();
        writeln!(s, "    {}", d.let_(f, "v0", "bls_fq_mul(a.c0, b.c0)")).unwrap();
        writeln!(s, "    {}", d.let_(f, "v1", "bls_fq_mul(a.c1, b.c1)")).unwrap();
        writeln!(
            s,
            "    {}",
            d.let_(
                f,
                "v2",
                "bls_fq_mul(bls_fq_add(a.c0, a.c1), bls_fq_add(b.c0, b.c1))"
            )
        )
        .unwrap();
        writeln!(
            s,
            "{}",
            pair("bls_fq_sub(v0, v1)", "bls_fq_sub(bls_fq_sub(v2, v0), v1)")
        )
        .unwrap();
        writeln!(s, "{}", d.func(t, "bls_fq2_sqr", &[(t, "a")])).unwrap();
        writeln!(s, "    {}", d.let_(f, "p", "bls_fq_mul(a.c0, a.c1)")).unwrap();
        writeln!(
            s,
            "{}",
            pair(
                "bls_fq_mul(bls_fq_add(a.c0, a.c1), bls_fq_sub(a.c0, a.c1))",
                "bls_fq_dbl(p)"
            )
        )
        .unwrap();
    }
    s
}
