//! XYZZ point arithmetic for both BLS12-381 groups, written once as a program over `Fq`
//! values and lowered two ways.
//!
//! A formula is a list of `Fq` instructions (`mul`, `add`, `sub`) over SSA values. G2's
//! `Fq2` products are expanded to `Fq` ones while the program is built (Karatsuba, and the
//! CPU's two-product square), so both groups lower through the same code and the
//! microcoded form needs nothing but `bls_fq_*`:
//!
//! * [`PointStyle::Straight`]: each instruction is a local, `v17 = bls_fq_mul(v3, v9)`.
//! * [`PointStyle::Microcoded`]: each instruction is a table row `op << 30 | dst << 20 |
//!   lhs << 10 | rhs` over a register file `R`, run by one loop that holds one
//!   `bls_fq_mul`, one `bls_fq_add` and one `bls_fq_sub` call site. Registers are assigned
//!   by a linear scan over the program (inputs pinned at `0 .. 8 deg`), so the file holds
//!   what is live at the widest point and no more: see [`vm_registers`].
//!
//! Every operation has the shape `pre`, then a test on `P` and `R`, then one of two tails:
//! the generic formula or the doubling one (two equal inputs), with `P == 0, R != 0`
//! returning the identity. That is the CPU's branch structure in
//! `snarkrs_field::bls12_381::point`, and with canonical arithmetic it makes the XYZZ
//! limbs bit-equal to the CPU's. Both BLS12-381 groups have odd order, so no finite point
//! has `y = 0` and the doubling never meets a zero `2y`.

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;
use std::ops::Range;

use super::{Dialect, Options, PointStyle};

/// `vm` kind: `a + b`, both XYZZ.
pub const PT_ADD: u32 = 0;
/// `vm` kind: `a + (b.x, b.y)`, `b` affine (its `zz`, `zzz` are ignored), `(0, 0)` the
/// identity.
pub const PT_MADD: u32 = 1;
/// `vm` kind: `2a`, `b` ignored.
pub const PT_DBL: u32 = 2;

/// Which group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Group {
    G1,
    G2,
}

impl Group {
    /// Extension degree of the coordinate field.
    pub const fn deg(self) -> usize {
        match self {
            Self::G1 => 1,
            Self::G2 => 2,
        }
    }
    /// Function prefix, `bls_g1`.
    pub const fn lo(self) -> &'static str {
        match self {
            Self::G1 => "bls_g1",
            Self::G2 => "bls_g2",
        }
    }
    /// Affine struct.
    pub const fn aff(self) -> &'static str {
        match self {
            Self::G1 => "BlsG1Aff",
            Self::G2 => "BlsG2Aff",
        }
    }
    /// XYZZ struct.
    pub const fn pt(self) -> &'static str {
        match self {
            Self::G1 => "BlsG1Xyzz",
            Self::G2 => "BlsG2Xyzz",
        }
    }
    /// Coordinate field function prefix and type.
    pub const fn f(self) -> &'static str {
        match self {
            Self::G1 => "bls_fq",
            Self::G2 => "bls_fq2",
        }
    }
    pub const fn fty(self) -> &'static str {
        match self {
            Self::G1 => "BlsFq",
            Self::G2 => "BlsFq2",
        }
    }
    /// The `Fq` components of one coordinate, as field-access suffixes.
    pub(super) fn comps(self) -> &'static [&'static str] {
        match self {
            Self::G1 => &[""],
            Self::G2 => &[".c0", ".c1"],
        }
    }
}

const COORDS: [&str; 4] = ["x", "y", "zz", "zzz"];

// ---------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum K {
    Mul = 0,
    Add = 1,
    Sub = 2,
}

#[derive(Clone, Copy, Debug)]
struct Ins {
    k: K,
    d: usize,
    a: usize,
    b: usize,
}

/// One coordinate-field element as its `Fq` component values.
type E = Vec<usize>;

/// SSA values `0 .. 8 deg` are the inputs: `a.x, a.y, a.zz, a.zzz`, then `b`'s, each `deg`
/// components wide.
struct Prog {
    deg: usize,
    next: usize,
    ins: Vec<Ins>,
}

impl Prog {
    fn new(deg: usize) -> Self {
        Self {
            deg,
            next: 8 * deg,
            ins: Vec::new(),
        }
    }

    fn input(&self, which: usize, coord: usize) -> E {
        let base = which * 4 * self.deg + coord * self.deg;
        (base..base + self.deg).collect()
    }

    fn op(&mut self, k: K, a: usize, b: usize) -> usize {
        let d = self.next;
        self.next += 1;
        self.ins.push(Ins { k, d, a, b });
        d
    }

    fn at(&self) -> usize {
        self.ins.len()
    }

    fn add(&mut self, x: &E, y: &E) -> E {
        x.iter()
            .zip(y)
            .map(|(a, b)| self.op(K::Add, *a, *b))
            .collect()
    }

    fn sub(&mut self, x: &E, y: &E) -> E {
        x.iter()
            .zip(y)
            .map(|(a, b)| self.op(K::Sub, *a, *b))
            .collect()
    }

    fn dbl(&mut self, x: &E) -> E {
        self.add(x, x)
    }

    fn mul(&mut self, x: &E, y: &E) -> E {
        if self.deg == 1 {
            return vec![self.op(K::Mul, x[0], y[0])];
        }
        // Karatsuba over u^2 = -1, the CPU RawFq2::mul.
        let v0 = self.op(K::Mul, x[0], y[0]);
        let v1 = self.op(K::Mul, x[1], y[1]);
        let sx = self.op(K::Add, x[0], x[1]);
        let sy = self.op(K::Add, y[0], y[1]);
        let s = self.op(K::Mul, sx, sy);
        let c0 = self.op(K::Sub, v0, v1);
        let t = self.op(K::Sub, s, v0);
        let c1 = self.op(K::Sub, t, v1);
        vec![c0, c1]
    }

    fn sqr(&mut self, x: &E) -> E {
        if self.deg == 1 {
            return vec![self.op(K::Mul, x[0], x[0])];
        }
        // (c0 + c1)(c0 - c1) + 2 c0 c1 u, the CPU RawFq2::sqr.
        let p = self.op(K::Mul, x[0], x[1]);
        let s = self.op(K::Add, x[0], x[1]);
        let t = self.op(K::Sub, x[0], x[1]);
        let c0 = self.op(K::Mul, s, t);
        let c1 = self.op(K::Add, p, p);
        vec![c0, c1]
    }
}

/// One operation: `pre`, a test on `check = (P, R)`, then `gen` or `dbl`.
struct Formula {
    prog: Prog,
    pre: Range<usize>,
    check: (E, E),
    gen: Range<usize>,
    gen_out: [E; 4],
    dbl: Range<usize>,
    dbl_out: [E; 4],
}

/// dbl-2008-s-1 when `zz` is given, mdbl-2008-s (`zz = zzz = 1`) when not.
fn doubling(p: &mut Prog, x: &E, y: &E, zz: Option<(&E, &E)>) -> [E; 4] {
    let u = p.dbl(y);
    let v = p.sqr(&u);
    let w = p.mul(&u, &v);
    let s = p.mul(x, &v);
    let xx = p.sqr(x);
    let xx2 = p.dbl(&xx);
    let m = p.add(&xx2, &xx);
    let m2 = p.sqr(&m);
    let s2 = p.dbl(&s);
    let x3 = p.sub(&m2, &s2);
    let sx = p.sub(&s, &x3);
    let t = p.mul(&m, &sx);
    let wy = p.mul(&w, y);
    let y3 = p.sub(&t, &wy);
    match zz {
        Some((zz, zzz)) => {
            let zz3 = p.mul(&v, zz);
            let zzz3 = p.mul(&w, zzz);
            [x3, y3, zz3, zzz3]
        }
        None => [x3, y3, v, w],
    }
}

/// The tail both additions share once `P = u2 - u1`, `R = s2 - s1` are known: `x1` is `u1`
/// (`X1` itself for the mixed form), `y1` is `s1`. `zz2` and `zzz2` are `None` for the mixed
/// form, where they are 1 and their products vanish.
fn generic_tail(
    p: &mut Prog,
    pr: (&E, &E),
    x1: &E,
    y1: &E,
    zz: (&E, Option<&E>),
    zzz: (&E, Option<&E>),
) -> [E; 4] {
    let (pd, rr) = pr;
    let pp = p.sqr(pd);
    let ppp = p.mul(pd, &pp);
    let q = p.mul(x1, &pp);
    let r2 = p.sqr(rr);
    let t = p.sub(&r2, &ppp);
    let q2 = p.dbl(&q);
    let x3 = p.sub(&t, &q2);
    let qx = p.sub(&q, &x3);
    let a = p.mul(rr, &qx);
    let b = p.mul(y1, &ppp);
    let y3 = p.sub(&a, &b);
    // ZZ3 = ZZ1 ZZ2 PP and ZZZ3 = ZZZ1 ZZZ2 PPP, the CPU's association.
    let zz3 = match zz.1 {
        Some(z2) => {
            let z = p.mul(zz.0, z2);
            p.mul(&z, &pp)
        }
        None => p.mul(zz.0, &pp),
    };
    let zzz3 = match zzz.1 {
        Some(z2) => {
            let z = p.mul(zzz.0, z2);
            p.mul(&z, &ppp)
        }
        None => p.mul(zzz.0, &ppp),
    };
    [x3, y3, zz3, zzz3]
}

/// add-2008-s, 12M + 2S over the coordinate field.
fn add_formula(deg: usize) -> Formula {
    let mut p = Prog::new(deg);
    let [ax, ay, azz, azzz] = [0, 1, 2, 3].map(|c| p.input(0, c));
    let [bx, by, bzz, bzzz] = [0, 1, 2, 3].map(|c| p.input(1, c));
    let s = p.at();
    let u1 = p.mul(&ax, &bzz);
    let u2 = p.mul(&bx, &azz);
    let s1 = p.mul(&ay, &bzzz);
    let s2 = p.mul(&by, &azzz);
    let pd = p.sub(&u2, &u1);
    let rr = p.sub(&s2, &s1);
    let pre = s..p.at();
    let g = p.at();
    let gen_out = generic_tail(
        &mut p,
        (&pd, &rr),
        &u1,
        &s1,
        (&azz, Some(&bzz)),
        (&azzz, Some(&bzzz)),
    );
    let gen = g..p.at();
    let t = p.at();
    let dbl_out = doubling(&mut p, &ax, &ay, Some((&azz, &azzz)));
    let dbl = t..p.at();
    Formula {
        prog: p,
        pre,
        check: (pd, rr),
        gen,
        gen_out,
        dbl,
        dbl_out,
    }
}

/// madd-2008-s, 8M + 2S over the coordinate field (the CPU's count; the `ZZ2 = 1`
/// products vanish).
fn madd_formula(deg: usize) -> Formula {
    let mut p = Prog::new(deg);
    let [ax, ay, azz, azzz] = [0, 1, 2, 3].map(|c| p.input(0, c));
    let (bx, by) = (p.input(1, 0), p.input(1, 1));
    let s = p.at();
    let u2 = p.mul(&bx, &azz);
    let s2 = p.mul(&by, &azzz);
    let pd = p.sub(&u2, &ax);
    let rr = p.sub(&s2, &ay);
    let pre = s..p.at();
    let g = p.at();
    let gen_out = generic_tail(&mut p, (&pd, &rr), &ax, &ay, (&azz, None), (&azzz, None));
    let gen = g..p.at();
    let t = p.at();
    let dbl_out = doubling(&mut p, &bx, &by, None);
    let dbl = t..p.at();
    Formula {
        prog: p,
        pre,
        check: (pd, rr),
        gen,
        gen_out,
        dbl,
        dbl_out,
    }
}

// ---------------------------------------------------------------------------
// Register allocation for the microcoded form
// ---------------------------------------------------------------------------

fn sources(ins: &[Ins]) -> HashSet<usize> {
    ins.iter().flat_map(|i| [i.a, i.b]).collect()
}

struct Alloc {
    reg: Vec<usize>,
    free: BTreeSet<usize>,
    top: usize,
}

impl Alloc {
    fn take(&mut self) -> usize {
        self.free.pop_first().unwrap_or_else(|| {
            self.top += 1;
            self.top - 1
        })
    }

    /// Linear scan over `ins`: a source dies at its last read in `ins` unless `keep` holds
    /// it, and dies before the destination is placed, so a row may write the register it
    /// reads (the loop reads both operands first).
    fn walk(&mut self, ins: &[Ins], keep: &HashSet<usize>) {
        let mut last = std::collections::HashMap::new();
        for (i, x) in ins.iter().enumerate() {
            last.insert(x.a, i);
            last.insert(x.b, i);
        }
        for (i, x) in ins.iter().enumerate() {
            let srcs: BTreeSet<usize> = [x.a, x.b].into();
            for v in srcs {
                if last.get(&v) == Some(&i) && !keep.contains(&v) {
                    self.free.insert(self.reg[v]);
                }
            }
            let r = self.take();
            self.reg[x.d] = r;
            if !last.contains_key(&x.d) && !keep.contains(&x.d) {
                self.free.insert(r);
            }
        }
    }
}

/// Registers for every value of `f`, and the file size.
fn allocate(f: &Formula) -> (Vec<usize>, usize) {
    let n_in = 8 * f.prog.deg;
    let ins = &f.prog.ins;
    let tails = [
        (&ins[f.gen.clone()], f.gen_out.concat()),
        (&ins[f.dbl.clone()], f.dbl_out.concat()),
    ];
    let mut live_out: HashSet<usize> = f.check.0.iter().chain(&f.check.1).copied().collect();
    for (t, outs) in &tails {
        live_out.extend(sources(t));
        live_out.extend(outs);
    }
    let mut a = Alloc {
        reg: vec![usize::MAX; f.prog.next],
        free: BTreeSet::new(),
        top: n_in,
    };
    let pre = &ins[f.pre.clone()];
    let pre_src = sources(pre);
    for v in 0..n_in {
        a.reg[v] = v;
        if !pre_src.contains(&v) && !live_out.contains(&v) {
            a.free.insert(v);
        }
    }
    a.walk(pre, &live_out);
    // Each tail starts from the state `pre` left, so the other tail's placements are not
    // seen. The tails' own values are disjoint, so their registers merge into one map.
    let (free, top, at_pre) = (a.free.clone(), a.top, a.reg.clone());
    let mut max = top;
    let mut merged = at_pre.clone();
    for (t, outs) in &tails {
        a.free = free.clone();
        a.top = top;
        a.reg = at_pre.clone();
        let need: HashSet<usize> = sources(t).into_iter().chain(outs.iter().copied()).collect();
        for &v in &live_out {
            if a.reg[v] != usize::MAX && !need.contains(&v) {
                a.free.insert(a.reg[v]);
            }
        }
        let keep: HashSet<usize> = outs.iter().copied().collect();
        a.walk(t, &keep);
        max = max.max(a.top);
        for x in *t {
            merged[x.d] = a.reg[x.d];
        }
    }
    (merged, max)
}

/// Size of `bls_gN_vm`'s register file, in `BlsFq` (48 bytes each): what the microcoded
/// form keeps live per thread beyond its arguments. Phase 5 to 7 occupancy arithmetic
/// starts here.
pub fn vm_registers(g: Group) -> usize {
    let (_, a) = allocate(&add_formula(g.deg()));
    let (_, m) = allocate(&madd_formula(g.deg()));
    a.max(m)
}

// ---------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------

/// `a.x.c0` for input value `v`, with the two operands named `a` and `b`.
fn input_path(g: Group, v: usize) -> String {
    let deg = g.deg();
    let (which, rest) = (v / (4 * deg), v % (4 * deg));
    let (coord, comp) = (rest / deg, rest % deg);
    format!("{}.{}{}", ["a", "b"][which], COORDS[coord], g.comps()[comp])
}

fn out_stores(g: Group, name: &str, out: &[E; 4], val: impl Fn(usize) -> String) -> String {
    let mut s = String::new();
    for (c, e) in out.iter().enumerate() {
        for (k, v) in e.iter().enumerate() {
            write!(s, " {name}.{}{} = {};", COORDS[c], g.comps()[k], val(*v)).unwrap();
        }
    }
    s
}

/// `R[reg]` for a value, `rn` the register file's name.
fn r_<'a>(rn: &'a str, reg: &'a [usize]) -> impl Fn(usize) -> String + 'a {
    move |v| format!("{rn}[{}]", reg[v])
}

fn all_zero(f: &str, e: &E, val: impl Fn(usize) -> String) -> String {
    e.iter()
        .map(|v| format!("{f}_is_zero({})", val(*v)))
        .collect::<Vec<_>>()
        .join(" && ")
}

/// The curve section for one group.
pub(crate) fn emit(d: Dialect, o: &Options, g: Group) -> String {
    let (lo, aff, pt, f, fty) = (g.lo(), g.aff(), g.pt(), g.f(), g.fty());
    let fb = 48 * g.deg();
    let mut s = format!(
        "\n// ---- {pt}: XYZZ over {fty}, x = X/ZZ, y = Y/ZZZ, identity ZZ == 0; affine (0, 0) \
         is infinity ({}) ----\n",
        o.tag()
    );
    s.push_str(&d.struct_(aff, &[(fty, "x"), (fty, "y")], 2 * fb));
    s.push_str(&d.struct_(
        pt,
        &[(fty, "x"), (fty, "y"), (fty, "zz"), (fty, "zzz")],
        4 * fb,
    ));

    writeln!(s, "{}", d.func(pt, &format!("{lo}_zero"), &[])).unwrap();
    writeln!(s, "    {}", d.decl(pt, "r")).unwrap();
    for c in COORDS {
        writeln!(s, "    r.{c} = {f}_zero();").unwrap();
    }
    writeln!(s, "    return r;\n}}").unwrap();
    writeln!(
        s,
        "{}\n    return {f}_is_zero(a.zz);\n}}",
        d.func("bool", &format!("{lo}_is_zero"), &[(pt, "a")])
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    return {f}_is_zero(p.x) && {f}_is_zero(p.y);\n}}",
        d.func("bool", &format!("{lo}_aff_is_inf"), &[(aff, "p")])
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    {}\n    r.x = x; r.y = y; r.zz = {f}_one(); r.zzz = {f}_one();\n    return r;\n}}",
        d.func(pt, &format!("{lo}_from_xy"), &[(fty, "x"), (fty, "y")]),
        d.decl(pt, "r")
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    if ({lo}_aff_is_inf(p)) {{ return {lo}_zero(); }}\n    return {lo}_from_xy(p.x, p.y);\n}}",
        d.func(pt, &format!("{lo}_from_affine"), &[(aff, "p")])
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    {}\n    r.x = a.x; r.y = {f}_neg(a.y); r.zz = a.zz; r.zzz = a.zzz;\n    return r;\n}}",
        d.func(pt, &format!("{lo}_neg"), &[(pt, "a")]),
        d.decl(pt, "r")
    )
    .unwrap();

    match o.point_style {
        PointStyle::Straight => straight(d, g, &mut s),
        PointStyle::Microcoded => microcoded(d, o, g, &mut s),
    }
    s
}

/// One straight-line function per operation, then a `vm` that dispatches to them (three
/// inlined bodies: only for kernels that do not care).
fn straight(d: Dialect, g: Group, s: &mut String) {
    let (lo, aff, pt) = (g.lo(), g.aff(), g.pt());
    let deg = g.deg();
    let fq = "BlsFq";
    let v = |x: usize| format!("v{x}");

    let body = |s: &mut String, f: &Formula, prologue: &str| {
        s.push_str(prologue);
        let ins = &f.prog.ins;
        let mut used: BTreeSet<usize> = sources(ins).into_iter().filter(|x| *x < 8 * deg).collect();
        used.extend(f.gen_out.concat().into_iter().filter(|x| *x < 8 * deg));
        used.extend(f.dbl_out.concat().into_iter().filter(|x| *x < 8 * deg));
        for i in used {
            writeln!(s, "    {}", d.let_(fq, &v(i), &input_path(g, i))).unwrap();
        }
        let line = |s: &mut String, x: &Ins, ind: &str| {
            let op = ["mul", "add", "sub"][x.k as usize];
            writeln!(
                s,
                "{ind}{}",
                d.let_(fq, &v(x.d), &format!("bls_fq_{op}({}, {})", v(x.a), v(x.b)))
            )
            .unwrap();
        };
        for x in &ins[f.pre.clone()] {
            line(s, x, "    ");
        }
        writeln!(
            s,
            "    if ({}) {{\n        if ({}) {{",
            all_zero("bls_fq", &f.check.0, v),
            all_zero("bls_fq", &f.check.1, v)
        )
        .unwrap();
        for x in &ins[f.dbl.clone()] {
            line(s, x, "            ");
        }
        writeln!(
            s,
            "            {}{}\n            return rd;\n        }}\n        return {lo}_zero();\n    }}",
            d.decl(pt, "rd"),
            out_stores(g, "rd", &f.dbl_out, v)
        )
        .unwrap();
        for x in &ins[f.gen.clone()] {
            line(s, x, "    ");
        }
        writeln!(
            s,
            "    {}{}\n    return rg;\n}}",
            d.decl(pt, "rg"),
            out_stores(g, "rg", &f.gen_out, v)
        )
        .unwrap();
    };

    writeln!(s, "// add-2008-s, straight-line.").unwrap();
    writeln!(
        s,
        "{}",
        d.func(pt, &format!("{lo}_add"), &[(pt, "a"), (pt, "b")])
    )
    .unwrap();
    body(
        s,
        &add_formula(deg),
        &format!(
            "    if ({lo}_is_zero(a)) {{ return b; }}\n    if ({lo}_is_zero(b)) {{ return a; }}\n"
        ),
    );

    writeln!(
        s,
        "// madd-2008-s, straight-line. `b` affine, (0, 0) the identity."
    )
    .unwrap();
    writeln!(
        s,
        "{}",
        d.func(pt, &format!("{lo}_madd"), &[(pt, "a"), (aff, "b")])
    )
    .unwrap();
    body(
        s,
        &madd_formula(deg),
        &format!(
            "    if ({lo}_aff_is_inf(b)) {{ return a; }}\n    if ({lo}_is_zero(a)) {{ return {lo}_from_xy(b.x, b.y); }}\n"
        ),
    );

    // dbl-2008-s-1: the add formula's doubling tail on its own.
    let f = add_formula(deg);
    writeln!(s, "// dbl-2008-s-1, straight-line.").unwrap();
    writeln!(s, "{}", d.func(pt, &format!("{lo}_dbl"), &[(pt, "a")])).unwrap();
    writeln!(s, "    if ({lo}_is_zero(a)) {{ return {lo}_zero(); }}").unwrap();
    let ins = &f.prog.ins[f.dbl.clone()];
    let used: BTreeSet<usize> = sources(ins).into_iter().filter(|x| *x < 4 * deg).collect();
    for i in used {
        writeln!(s, "    {}", d.let_(fq, &v(i), &input_path(g, i))).unwrap();
    }
    for x in ins {
        let op = ["mul", "add", "sub"][x.k as usize];
        writeln!(
            s,
            "    {}",
            d.let_(fq, &v(x.d), &format!("bls_fq_{op}({}, {})", v(x.a), v(x.b)))
        )
        .unwrap();
    }
    writeln!(
        s,
        "    {}{}\n    return rd;\n}}",
        d.decl(pt, "rd"),
        out_stores(g, "rd", &f.dbl_out, v)
    )
    .unwrap();

    writeln!(
        s,
        "// Dispatch by kind ({PT_ADD} add, {PT_MADD} madd, {PT_DBL} dbl). Inlines all three bodies."
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    if (kind == {PT_ADD}u) {{ return {lo}_add(a, b); }}\n    if (kind == {PT_MADD}u) {{\n        {}\n        p.x = b.x; p.y = b.y;\n        return {lo}_madd(a, p);\n    }}\n    return {lo}_dbl(a);\n}}",
        d.func(pt, &format!("{lo}_vm"), &[(d.u32(), "kind"), (pt, "a"), (pt, "b")]),
        d.decl(aff, "p")
    )
    .unwrap();
}

/// The table-driven form. One function, `bls_gN_vm`, holds the only `bls_fq_mul` call site
/// for every point operation of the group.
fn microcoded(d: Dialect, o: &Options, g: Group, s: &mut String) {
    let (lo, aff, pt, f) = (g.lo(), g.aff(), g.pt(), g.f());
    let deg = g.deg();
    let up = lo.to_uppercase();
    let forms = [add_formula(deg), madd_formula(deg)];
    let allocs: Vec<(Vec<usize>, usize)> = forms.iter().map(allocate).collect();
    let nregs = allocs.iter().map(|a| a.1).max().unwrap();
    assert!(nregs < 1024, "register index field is 10 bits");

    // One table: add pre, gen, dbl, then madd pre, gen, dbl.
    let mut words = Vec::new();
    let mut seg = Vec::new();
    for (fm, (reg, _)) in forms.iter().zip(&allocs) {
        for r in [&fm.pre, &fm.gen, &fm.dbl] {
            let start = words.len();
            for x in &fm.prog.ins[r.clone()] {
                words.push(
                    ((x.k as u32) << 30)
                        | ((reg[x.d] as u32) << 20)
                        | ((reg[x.a] as u32) << 10)
                        | reg[x.b] as u32,
                );
            }
            seg.push((start, words.len()));
        }
    }
    let [ap, ag, ad, mp, mg, md] = [0, 1, 2, 3, 4, 5].map(|i| seg[i]);
    let muls = forms
        .iter()
        .map(|fm| fm.prog.ins.iter().filter(|x| x.k == K::Mul).count())
        .collect::<Vec<_>>();
    writeln!(
        s,
        "// Microcode for {lo}_vm: rows op << 30 | dst << 20 | lhs << 10 | rhs over R[{nregs}] \
         ({} bytes), op 0 mul 1 add 2 sub.\n// add rows [{}, {}) [{}, {}) [{}, {}), madd [{}, {}) \
         [{}, {}) [{}, {}); {} and {} Fq products in all.",
        nregs * 48,
        ap.0,
        ap.1,
        ag.0,
        ag.1,
        ad.0,
        ad.1,
        mp.0,
        mp.1,
        mg.0,
        mg.1,
        md.0,
        md.1,
        muls[0],
        muls[1]
    )
    .unwrap();
    s.push_str(&d.table(&format!("{up}_VM"), &words));

    // Every register is written before it is read (the allocation is a linear scan over
    // SSA values), so a file that outlives the call needs no clearing.
    let private = d == Dialect::Wgsl && o.wgsl_private_regs;
    let regs = format!("{up}_R");
    let rn: &str = if private { &regs } else { "R" };
    if private {
        writeln!(s, "var<private> {rn}: array<BlsFq, {nregs}>;").unwrap();
    }
    let u = d.u32();
    writeln!(
        s,
        "// {PT_ADD} add, {PT_MADD} madd (b affine in b.x, b.y), {PT_DBL} dbl. Call it from ONE \
         site per kernel: each call\n// site is a whole inlined copy, and several over a big \
         struct is the Apple/WebKit miscompile."
    )
    .unwrap();
    writeln!(
        s,
        "{}",
        d.func(
            pt,
            &format!("{lo}_vm"),
            &[(u, "kind"), (pt, "a"), (pt, "b")]
        )
    )
    .unwrap();
    writeln!(
        s,
        "    if (kind == {PT_ADD}u) {{\n        if ({lo}_is_zero(a)) {{ return b; }}\n        if ({lo}_is_zero(b)) {{ return a; }}\n    }} else if (kind == {PT_MADD}u) {{\n        if ({f}_is_zero(b.x) && {f}_is_zero(b.y)) {{ return a; }}\n        if ({lo}_is_zero(a)) {{ return {lo}_from_xy(b.x, b.y); }}\n    }} else {{\n        if ({lo}_is_zero(a)) {{ return {lo}_zero(); }}\n    }}"
    )
    .unwrap();
    if !private {
        writeln!(s, "    {}", d.array("BlsFq", "R", nregs)).unwrap();
    }
    for v in 0..8 * deg {
        writeln!(s, "    {rn}[{v}] = {};", input_path(g, v)).unwrap();
    }
    writeln!(s, "    {}", d.var(u, "i", &format!("{}u", ap.0))).unwrap();
    writeln!(s, "    {}", d.var(u, "end", &format!("{}u", ap.1))).unwrap();
    writeln!(s, "    {}", d.var(u, "mode", "0u")).unwrap();
    writeln!(
        s,
        "    if (kind == {PT_MADD}u) {{ i = {}u; end = {}u; }}\n    if (kind == {PT_DBL}u) {{ i = {}u; end = {}u; mode = 2u; }}",
        mp.0, mp.1, ad.0, ad.1
    )
    .unwrap();
    let (ra, rm) = (&allocs[0].0, &allocs[1].0);
    writeln!(s, "    {}", d.loop_()).unwrap();
    writeln!(s, "        if (i == end) {{").unwrap();
    writeln!(s, "            if (mode != 0u) {{ break; }}").unwrap();
    writeln!(s, "            {}", d.var("bool", "pz", "false")).unwrap();
    writeln!(s, "            {}", d.var("bool", "rz", "false")).unwrap();
    writeln!(
        s,
        "            if (kind == {PT_ADD}u) {{\n                pz = {};\n                rz = {};\n            }} else {{\n                pz = {};\n                rz = {};\n            }}",
        all_zero("bls_fq", &forms[0].check.0, r_(rn, ra)),
        all_zero("bls_fq", &forms[0].check.1, r_(rn, ra)),
        all_zero("bls_fq", &forms[1].check.0, r_(rn, rm)),
        all_zero("bls_fq", &forms[1].check.1, r_(rn, rm)),
    )
    .unwrap();
    writeln!(s, "            if (pz && !rz) {{ return {lo}_zero(); }}").unwrap();
    writeln!(s, "            mode = {};", d.sel("1u", "2u", "pz")).unwrap();
    writeln!(
        s,
        "            if (kind == {PT_ADD}u) {{\n                i = {};\n                end = {};\n            }} else {{\n                i = {};\n                end = {};\n            }}",
        d.sel(&format!("{}u", ag.0), &format!("{}u", ad.0), "pz"),
        d.sel(&format!("{}u", ag.1), &format!("{}u", ad.1), "pz"),
        d.sel(&format!("{}u", mg.0), &format!("{}u", md.0), "pz"),
        d.sel(&format!("{}u", mg.1), &format!("{}u", md.1), "pz"),
    )
    .unwrap();
    writeln!(s, "        }} else {{").unwrap();
    writeln!(s, "            {}", d.let_(u, "w", &format!("{up}_VM[i]"))).unwrap();
    writeln!(
        s,
        "            {}",
        d.let_("BlsFq", "x", &format!("{rn}[(w >> 10u) & 1023u]"))
    )
    .unwrap();
    writeln!(
        s,
        "            {}",
        d.let_("BlsFq", "y", &format!("{rn}[w & 1023u]"))
    )
    .unwrap();
    writeln!(s, "            {}", d.decl("BlsFq", "o")).unwrap();
    writeln!(
        s,
        "            if ((w >> 30u) == 0u) {{ o = bls_fq_mul(x, y); }} else if ((w >> 30u) == 1u) {{ o = bls_fq_add(x, y); }} else {{ o = bls_fq_sub(x, y); }}"
    )
    .unwrap();
    writeln!(s, "            {rn}[(w >> 20u) & 1023u] = o;").unwrap();
    writeln!(s, "            i = i + 1u;").unwrap();
    writeln!(s, "        }}\n    }}").unwrap();
    writeln!(s, "    {}", d.decl(pt, "r")).unwrap();
    writeln!(
        s,
        "    if (kind == {PT_MADD}u) {{\n        if (mode == 1u) {{{} }} else {{{} }}\n    }} else {{\n        if (mode == 1u) {{{} }} else {{{} }}\n    }}\n    return r;\n}}",
        out_stores(g, "r", &forms[1].gen_out, r_(rn, rm)),
        out_stores(g, "r", &forms[1].dbl_out, r_(rn, rm)),
        out_stores(g, "r", &forms[0].gen_out, r_(rn, ra)),
        out_stores(g, "r", &forms[0].dbl_out, r_(rn, ra)),
    )
    .unwrap();

    // Thin wrappers. Each is a whole VM when inlined; see the comment on the VM.
    writeln!(
        s,
        "{}\n    return {lo}_vm({PT_ADD}u, a, b);\n}}",
        d.func(pt, &format!("{lo}_add"), &[(pt, "a"), (pt, "b")])
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    {}\n    q.x = b.x; q.y = b.y; q.zz = {f}_zero(); q.zzz = {f}_zero();\n    return {lo}_vm({PT_MADD}u, a, q);\n}}",
        d.func(pt, &format!("{lo}_madd"), &[(pt, "a"), (aff, "b")]),
        d.decl(pt, "q")
    )
    .unwrap();
    writeln!(
        s,
        "{}\n    return {lo}_vm({PT_DBL}u, a, a);\n}}",
        d.func(pt, &format!("{lo}_dbl"), &[(pt, "a")])
    )
    .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};

    /// Runs a formula's straight-line program on the CPU raw layer: the same instruction
    /// list both emitted forms lower, checked against the CPU point code before any GPU is
    /// involved.
    fn run(f: &Formula, inputs: &[RawFq], gen_or_dbl: Option<bool>) -> Option<Vec<RawFq>> {
        let mut val = vec![RawFq::ZERO; f.prog.next];
        val[..inputs.len()].copy_from_slice(inputs);
        let exec = |val: &mut Vec<RawFq>, r: Range<usize>| {
            for x in &f.prog.ins[r] {
                val[x.d] = match x.k {
                    K::Mul => val[x.a].mul(val[x.b]),
                    K::Add => val[x.a].add(val[x.b]),
                    K::Sub => val[x.a].sub(val[x.b]),
                };
            }
        };
        let take = |val: &Vec<RawFq>, out: &[E; 4]| out.concat().iter().map(|v| val[*v]).collect();
        if gen_or_dbl == Some(false) {
            exec(&mut val, f.dbl.clone());
            return Some(take(&val, &f.dbl_out));
        }
        exec(&mut val, f.pre.clone());
        let pz = f.check.0.iter().all(|v| val[*v].is_zero());
        let rz = f.check.1.iter().all(|v| val[*v].is_zero());
        if pz && !rz {
            return None;
        }
        if pz {
            exec(&mut val, f.dbl.clone());
            Some(take(&val, &f.dbl_out))
        } else {
            exec(&mut val, f.gen.clone());
            Some(take(&val, &f.gen_out))
        }
    }

    /// And the same through the allocated registers, row by row as the VM runs it, so a bad
    /// allocation fails here and not on a GPU.
    fn run_vm(f: &Formula, inputs: &[RawFq], dbl_only: bool) -> Option<Vec<RawFq>> {
        let (reg, n) = allocate(f);
        let mut r = vec![RawFq([0xdead; 6]); n];
        r[..inputs.len()].copy_from_slice(inputs);
        let exec = |r: &mut Vec<RawFq>, s: Range<usize>| {
            for x in &f.prog.ins[s] {
                let (a, b) = (r[reg[x.a]], r[reg[x.b]]);
                r[reg[x.d]] = match x.k {
                    K::Mul => a.mul(b),
                    K::Add => a.add(b),
                    K::Sub => a.sub(b),
                };
            }
        };
        let take = |r: &Vec<RawFq>, out: &[E; 4]| out.concat().iter().map(|v| r[reg[*v]]).collect();
        if dbl_only {
            exec(&mut r, f.dbl.clone());
            return Some(take(&r, &f.dbl_out));
        }
        exec(&mut r, f.pre.clone());
        let pz = f.check.0.iter().all(|v| r[reg[*v]].is_zero());
        let rz = f.check.1.iter().all(|v| r[reg[*v]].is_zero());
        if pz && !rz {
            return None;
        }
        if pz {
            exec(&mut r, f.dbl.clone());
            Some(take(&r, &f.dbl_out))
        } else {
            exec(&mut r, f.gen.clone());
            Some(take(&r, &f.gen_out))
        }
    }

    use snarkrs_field::bls12_381::point::Xyzz;
    use snarkrs_field::bls12_381::{G1Projective, G2Projective};
    use snarkrs_field::{CurveGroup, PrimeGroup};

    fn flat1(p: &Xyzz<RawFq>) -> Vec<RawFq> {
        vec![p.x, p.y, p.zz, p.zzz]
    }
    fn flat2(p: &Xyzz<RawFq2>) -> Vec<RawFq> {
        [p.x, p.y, p.zz, p.zzz]
            .iter()
            .flat_map(|c| [c.c0, c.c1])
            .collect()
    }

    /// Random XYZZ points with a nontrivial Z, the CPU's own representation.
    fn g1_pts(n: usize, seed: u64) -> Vec<Xyzz<RawFq>> {
        let mut rng = crate::testrng::SplitMix64(seed);
        (0..n)
            .map(|_| {
                let p = (G1Projective::generator() * crate::bls12_381::testrng::fr(&mut rng))
                    .into_affine();
                let mut a = Xyzz::from_affine(RawFq::from_fq(&p.x), RawFq::from_fq(&p.y));
                a.madd(RawFq::from_fq(&p.x), RawFq::from_fq(&p.y));
                a.add_assign(&Xyzz::from_affine(RawFq::from_fq(&p.x), RawFq::from_fq(&p.y)).dbl());
                a
            })
            .collect()
    }

    fn g2_pts(n: usize, seed: u64) -> Vec<(Xyzz<RawFq2>, [RawFq2; 2])> {
        let mut rng = crate::testrng::SplitMix64(seed);
        (0..n)
            .map(|_| {
                let p = (G2Projective::generator() * crate::bls12_381::testrng::fr(&mut rng))
                    .into_affine();
                let (x, y) = (RawFq2::from_fq2(&p.x), RawFq2::from_fq2(&p.y));
                let mut a = Xyzz::from_affine(x, y);
                a.add_assign(&Xyzz::from_affine(x, y).dbl());
                (a, [x, y])
            })
            .collect()
    }

    #[test]
    fn programs_and_their_allocation_match_the_cpu_point_code() {
        let (add1, madd1) = (add_formula(1), madd_formula(1));
        let ps = g1_pts(24, 1);
        for i in 0..ps.len() {
            let (a, b) = (ps[i], ps[(i + 1) % ps.len()]);
            // generic, doubling (a + a), and cancellation (a - a)
            for (b, label) in [(b, "gen"), (a, "dbl"), (a.neg(), "cancel")] {
                let mut want = a;
                want.add_assign(&b);
                let inp = [flat1(&a), flat1(&b)].concat();
                for got in [run(&add1, &inp, None), run_vm(&add1, &inp, false)] {
                    match got {
                        None => assert!(want.is_zero(), "add {label}"),
                        Some(v) => assert_eq!(v, flat1(&want), "add {label}"),
                    }
                }
            }
            let want = a.dbl();
            let inp = [flat1(&a), flat1(&a)].concat();
            assert_eq!(run(&add1, &inp, Some(false)).unwrap(), flat1(&want));
            assert_eq!(run_vm(&add1, &inp, true).unwrap(), flat1(&want));

            // madd against an affine base, including base == acc and base == -acc
            let aff = |p: &Xyzz<RawFq>| {
                let x = p.x.mul(p.zz.inv().unwrap());
                let y = p.y.mul(p.zzz.inv().unwrap());
                (x, y)
            };
            let (bx, by) = aff(&b);
            let (ax, ay) = aff(&a);
            for (bx, by, label) in [(bx, by, "gen"), (ax, ay, "dbl"), (ax, ay.neg(), "cancel")] {
                let mut want = a;
                want.madd(bx, by);
                let inp = [flat1(&a), vec![bx, by, RawFq::ZERO, RawFq::ZERO]].concat();
                for got in [run(&madd1, &inp, None), run_vm(&madd1, &inp, false)] {
                    match got {
                        None => assert!(want.is_zero(), "madd {label}"),
                        Some(v) => assert_eq!(v, flat1(&want), "madd {label}"),
                    }
                }
            }
        }

        let (add2, madd2) = (add_formula(2), madd_formula(2));
        let qs = g2_pts(12, 2);
        for i in 0..qs.len() {
            let (a, [ax, ay]) = qs[i];
            let (b, [bx, by]) = qs[(i + 1) % qs.len()];
            for (b, label) in [(b, "gen"), (a, "dbl"), (a.neg(), "cancel")] {
                let mut want = a;
                want.add_assign(&b);
                let inp = [flat2(&a), flat2(&b)].concat();
                for got in [run(&add2, &inp, None), run_vm(&add2, &inp, false)] {
                    match got {
                        None => assert!(want.is_zero(), "g2 add {label}"),
                        Some(v) => assert_eq!(v, flat2(&want), "g2 add {label}"),
                    }
                }
            }
            let inp = [flat2(&a), flat2(&a)].concat();
            assert_eq!(run_vm(&add2, &inp, true).unwrap(), flat2(&a.dbl()));
            for (x, y, label) in [(bx, by, "gen"), (ax, ay, "dbl"), (ax, ay.neg(), "cancel")] {
                // `a` is 3P, so (ax, ay) = P is not a's affine point; use a's own for the
                // special cases.
                let (x, y) = if label == "gen" {
                    (x, y)
                } else {
                    let ux = a.x.mul(a.zz.inv().unwrap());
                    let uy = a.y.mul(a.zzz.inv().unwrap());
                    (ux, if label == "dbl" { uy } else { uy.neg() })
                };
                let mut want = a;
                want.madd(x, y);
                let inp = [
                    flat2(&a),
                    vec![x.c0, x.c1, y.c0, y.c1],
                    vec![RawFq::ZERO; 4],
                ]
                .concat();
                for got in [run(&madd2, &inp, None), run_vm(&madd2, &inp, false)] {
                    match got {
                        None => assert!(want.is_zero(), "g2 madd {label}"),
                        Some(v) => assert_eq!(v, flat2(&want), "g2 madd {label}"),
                    }
                }
            }
            let _ = (ax, ay);
        }
    }

    #[test]
    fn product_counts_are_the_textbook_ones() {
        let muls = |f: &Formula| f.prog.ins.iter().filter(|x| x.k == K::Mul).count();
        let seg =
            |f: &Formula, r: Range<usize>| f.prog.ins[r].iter().filter(|x| x.k == K::Mul).count();
        // G1: add 12M + 2S, its doubling tail 6M + 3S; madd 8M + 2S, mdbl 3M + 4S.
        let a = add_formula(1);
        assert_eq!(seg(&a, a.pre.clone()) + seg(&a, a.gen.clone()), 14);
        assert_eq!(seg(&a, a.dbl.clone()), 9);
        let m = madd_formula(1);
        assert_eq!(seg(&m, m.pre.clone()) + seg(&m, m.gen.clone()), 10);
        assert_eq!(seg(&m, m.dbl.clone()), 7);
        // G2 is three Fq products per Fq2 product and two per square.
        let a2 = add_formula(2);
        assert_eq!(
            seg(&a2, a2.pre.clone()) + seg(&a2, a2.gen.clone()),
            12 * 3 + 2 * 2
        );
        assert!(muls(&a2) > muls(&a));
    }

    #[test]
    fn the_register_files_are_small() {
        // Pinned so a formula edit that blows up the live set is noticed.
        assert_eq!(vm_registers(Group::G1), 11);
        assert_eq!(vm_registers(Group::G2), 22);
    }
}
