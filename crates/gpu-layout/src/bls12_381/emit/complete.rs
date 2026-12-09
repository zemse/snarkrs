//! Projective points with the complete formulas of Renes, Costello and Batina (2016), for
//! both BLS12-381 groups: the arithmetic a constant-work kernel adds with.
//!
//! [`super::point`]'s XYZZ formulas test for the identity and for equal inputs and branch,
//! as the CPU's do. These have no case at all: one polynomial map gives the sum of any
//! two points, the identity `(0 : 1 : 0)`, a doubling and a cancellation included, so an
//! addition costs the same whatever it adds. Algorithm 7 (`a = 0`) is 12M, two products
//! by `3b` and 19 additions; algorithm 9 doubles in 6M + 2S and one product by `3b`. The
//! products by `3b` are additions: `b = 4` on G1 and `4(1 + u)` on G2, so `3b` is 12 and
//! `12(1 + u)`, and `12 (c0 + c1 u)(1 + u) = 12 (c0 - c1) + 12 (c0 + c1) u`.
//!
//! The coordinates are not the CPU's: a sum's projective limbs are some representative
//! of the point, and only [`emit`]'s `to_xyzz` (then the host's normalisation) brings it
//! back to a comparable form. Emitted only where a kernel asks for it, never by
//! [`super::prelude`], so the shipped preludes are unchanged.

use std::fmt::Write as _;

use super::point::Group;
use super::Dialect;

/// The projective struct's name, `BlsG1Proj`.
pub const fn proj(g: Group) -> &'static str {
    match g {
        Group::G1 => "BlsG1Proj",
        Group::G2 => "BlsG2Proj",
    }
}

/// `{lo}_mul_b3`: twelve times the input over the additions, and on G2 the `1 + u`.
fn mul_b3(d: Dialect, g: Group, s: &mut String) {
    let (lo, fty) = (g.lo(), g.fty());
    let x12 = |s: &mut String, a: &str, out: &str| {
        writeln!(
            s,
            "    {}",
            d.let_(
                "BlsFq",
                &format!("{out}2"),
                &format!("bls_fq_add({a}, {a})")
            )
        )
        .unwrap();
        writeln!(
            s,
            "    {}",
            d.let_(
                "BlsFq",
                &format!("{out}4"),
                &format!("bls_fq_add({out}2, {out}2)")
            )
        )
        .unwrap();
        writeln!(
            s,
            "    {}",
            d.let_(
                "BlsFq",
                &format!("{out}8"),
                &format!("bls_fq_add({out}4, {out}4)")
            )
        )
        .unwrap();
        writeln!(
            s,
            "    {}",
            d.let_("BlsFq", out, &format!("bls_fq_add({out}8, {out}4)"))
        )
        .unwrap();
    };
    writeln!(s, "{}", d.func(fty, &format!("{lo}_mul_b3"), &[(fty, "a")])).unwrap();
    match g {
        Group::G1 => {
            x12(s, "a", "r");
            writeln!(s, "    return r;\n}}").unwrap();
        }
        Group::G2 => {
            writeln!(s, "    {}", d.let_("BlsFq", "d0", "bls_fq_sub(a.c0, a.c1)")).unwrap();
            writeln!(s, "    {}", d.let_("BlsFq", "d1", "bls_fq_add(a.c0, a.c1)")).unwrap();
            x12(s, "d0", "e0");
            x12(s, "d1", "e1");
            writeln!(s, "    {}", d.decl(fty, "r")).unwrap();
            writeln!(s, "    r.c0 = e0;\n    r.c1 = e1;\n    return r;\n}}").unwrap();
        }
    }
}

/// The projective section for one group: the struct, and `{lo}_proj_{zero, add, dbl,
/// select, from_xyzz}`, `{lo}_proj_to_xyzz`, `{lo}_mul_b3`. Needs [`super::field`] and
/// the group's [`super::curve`] in front of it.
pub fn emit(d: Dialect, g: Group) -> String {
    let (lo, pt, f, fty) = (g.lo(), g.pt(), g.f(), g.fty());
    let pj = proj(g);
    let mut s = format!(
        "\n// ---- {pj}: projective over {fty}, (X : Y : Z), identity (0 : 1 : 0); complete \
         formulas (Renes, Costello, Batina 2016) ----\n"
    );
    s.push_str(&d.struct_(pj, &[(fty, "x"), (fty, "y"), (fty, "z")], 3 * 48 * g.deg()));
    mul_b3(d, g, &mut s);

    writeln!(s, "{}", d.func(pj, &format!("{lo}_proj_zero"), &[])).unwrap();
    writeln!(s, "    {}", d.decl(pj, "r")).unwrap();
    writeln!(
        s,
        "    r.x = {f}_zero();\n    r.y = {f}_one();\n    r.z = {f}_zero();"
    )
    .unwrap();
    writeln!(s, "    return r;\n}}").unwrap();

    // Algorithm 7, a = 0.
    //   X3 = (X1 Y2 + X2 Y1)(Y1 Y2 - 3b Z1 Z2) - 3b (Y1 Z2 + Y2 Z1)(X1 Z2 + X2 Z1)
    //   Y3 = (Y1 Y2 + 3b Z1 Z2)(Y1 Y2 - 3b Z1 Z2) + 9b X1 X2 (X1 Z2 + X2 Z1)
    //   Z3 = (Y1 Z2 + Y2 Z1)(Y1 Y2 + 3b Z1 Z2) + 3 X1 X2 (X1 Y2 + X2 Y1)
    writeln!(
        s,
        "{}",
        d.func(pj, &format!("{lo}_proj_add"), &[(pj, "a"), (pj, "b")])
    )
    .unwrap();
    let body: [(&str, String); 16] = [
        ("t0", format!("{f}_mul(a.x, b.x)")),
        ("t1", format!("{f}_mul(a.y, b.y)")),
        ("t2", format!("{f}_mul(a.z, b.z)")),
        (
            "u3",
            format!("{f}_mul({f}_add(a.x, a.y), {f}_add(b.x, b.y))"),
        ),
        ("t3", format!("{f}_sub(u3, {f}_add(t0, t1))")),
        (
            "u4",
            format!("{f}_mul({f}_add(a.y, a.z), {f}_add(b.y, b.z))"),
        ),
        ("t4", format!("{f}_sub(u4, {f}_add(t1, t2))")),
        (
            "u5",
            format!("{f}_mul({f}_add(a.x, a.z), {f}_add(b.x, b.z))"),
        ),
        ("t5", format!("{f}_sub(u5, {f}_add(t0, t2))")),
        ("x3", format!("{f}_add({f}_add(t0, t0), t0)")),
        ("z2", format!("{lo}_mul_b3(t2)")),
        ("p", format!("{f}_add(t1, z2)")),
        ("m", format!("{f}_sub(t1, z2)")),
        ("y5", format!("{lo}_mul_b3(t5)")),
        ("rx", format!("{f}_sub({f}_mul(t3, m), {f}_mul(t4, y5))")),
        ("ry", format!("{f}_add({f}_mul(p, m), {f}_mul(y5, x3))")),
    ];
    for (name, e) in &body {
        writeln!(s, "    {}", d.let_(fty, name, e)).unwrap();
    }
    writeln!(s, "    {}", d.decl(pj, "r")).unwrap();
    writeln!(
        s,
        "    r.x = rx;\n    r.y = ry;\n    r.z = {f}_add({f}_mul(t4, p), {f}_mul(x3, t3));\n    return r;\n}}"
    )
    .unwrap();

    // Algorithm 9, a = 0; the identity maps to itself.
    //   X3 = 2 X Y (Y^2 - 9b Z^2)
    //   Y3 = (Y^2 - 9b Z^2)(Y^2 + 3b Z^2) + 24b Y^2 Z^2
    //   Z3 = 8 Y^3 Z
    writeln!(s, "{}", d.func(pj, &format!("{lo}_proj_dbl"), &[(pj, "p")])).unwrap();
    let body: [(&str, String); 11] = [
        ("t0", format!("{f}_sqr(p.y)")),
        ("y2", format!("{f}_add(t0, t0)")),
        ("y4", format!("{f}_add(y2, y2)")),
        ("y8", format!("{f}_add(y4, y4)")),
        ("t1", format!("{f}_mul(p.y, p.z)")),
        ("t2", format!("{lo}_mul_b3({f}_sqr(p.z))")),
        ("x3", format!("{f}_mul(t2, y8)")),
        ("y3", format!("{f}_add(t0, t2)")),
        ("t9", format!("{f}_add({f}_add(t2, t2), t2)")),
        ("t6", format!("{f}_sub(t0, t9)")),
        ("xy", format!("{f}_mul(t6, {f}_mul(p.x, p.y))")),
    ];
    for (name, e) in &body {
        writeln!(s, "    {}", d.let_(fty, name, e)).unwrap();
    }
    writeln!(s, "    {}", d.decl(pj, "r")).unwrap();
    writeln!(
        s,
        "    r.x = {f}_add(xy, xy);\n    r.y = {f}_add({f}_mul(t6, y3), x3);\n    r.z = {f}_mul(t1, y8);\n    return r;\n}}"
    )
    .unwrap();

    // `c ? a : b`, limb by limb, with no branch.
    writeln!(
        s,
        "{}",
        d.func(
            pj,
            &format!("{lo}_proj_select"),
            &[("bool", "c"), (pj, "a"), (pj, "b")]
        )
    )
    .unwrap();
    writeln!(s, "    {}", d.decl(pj, "r")).unwrap();
    writeln!(s, "    {}", d.for_("i", "12u")).unwrap();
    for coord in ["x", "y", "z"] {
        for comp in g.comps() {
            let at = format!("{coord}{comp}.v[i]");
            writeln!(
                s,
                "        r.{at} = {};",
                d.sel(&format!("b.{at}"), &format!("a.{at}"), "c")
            )
            .unwrap();
        }
    }
    writeln!(s, "    }}\n    return r;\n}}").unwrap();

    // (X/ZZ, Y/ZZZ) = (X ZZZ : Y ZZ : ZZ ZZZ). The XYZZ identity (ZZ = 0) would map to
    // (0 : 0 : 0), not a point, so its Y becomes 1 by select.
    writeln!(
        s,
        "{}",
        d.func(pj, &format!("{lo}_proj_from_xyzz"), &[(pt, "p")])
    )
    .unwrap();
    writeln!(s, "    {}", d.decl(pj, "r")).unwrap();
    writeln!(
        s,
        "    r.x = {f}_mul(p.x, p.zzz);\n    r.y = {f}_mul(p.y, p.zz);\n    r.z = {f}_mul(p.zz, p.zzz);"
    )
    .unwrap();
    writeln!(
        s,
        "    {}",
        d.let_("bool", "inf", &format!("{f}_is_zero(p.zz)"))
    )
    .unwrap();
    writeln!(s, "    {}", d.let_(fty, "one", &format!("{f}_one()"))).unwrap();
    writeln!(s, "    {}", d.for_("i", "12u")).unwrap();
    for comp in g.comps() {
        let at = format!("y{comp}.v[i]");
        let one = format!("one{comp}.v[i]");
        writeln!(
            s,
            "        r.{at} = {};",
            d.sel(&format!("r.{at}"), &one, "inf")
        )
        .unwrap();
    }
    writeln!(s, "    }}\n    return r;\n}}").unwrap();

    // (X/Z, Y/Z) = (X Z, Y Z^2, Z^2, Z^3). Z = 0 gives all zero, the XYZZ identity.
    writeln!(
        s,
        "{}",
        d.func(pt, &format!("{lo}_proj_to_xyzz"), &[(pj, "p")])
    )
    .unwrap();
    writeln!(s, "    {}", d.decl(pt, "r")).unwrap();
    writeln!(
        s,
        "    r.zz = {f}_sqr(p.z);\n    r.zzz = {f}_mul(r.zz, p.z);\n    r.x = {f}_mul(p.x, p.z);\n    r.y = {f}_mul(p.y, r.zz);\n    return r;\n}}"
    )
    .unwrap();
    s
}
