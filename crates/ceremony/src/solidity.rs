//! `zkey export solidityverifier`: a Groth16 verifier contract for the EVM, generated from
//! a zkey's verification key.
//!
//! snarkjs renders `templates/verifier_groth16.sol.ejs`, which is GPL-3.0; this workspace is
//! MIT OR Apache-2.0, so the contract here is written from the verification equation and
//! the precompile specs rather than from that template. What it keeps from snarkjs is only
//! the external interface, because that is what `zkey export soliditycalldata` output is
//! fed to and what deployed callers link against:
//!
//! * contract `Groth16Verifier`, `pragma solidity >=0.7.0 <0.9.0`;
//! * `verifyProof(uint[2] calldata _pA, uint[2][2] calldata _pB, uint[2] calldata _pC,
//!   uint[N] calldata _pubSignals) public view returns (bool)`, `N = nPublic`.
//!
//! The check is `e(-A, B) e(alpha, beta) e(vk_x, gamma) e(C, delta) == 1` with
//! `vk_x = IC_0 + sum s_i IC_i`, built from the three BN254 precompiles: `0x06` ecAdd and
//! `0x07` ecMul (EIP-196) for `vk_x`, and `0x08` the pairing check (EIP-197). Every failure
//! returns `false` rather than reverting, which is what a caller of snarkjs' contract sees:
//!
//! * a public signal `>= r` is refused explicitly. `0x07` reduces its scalar mod `r`, so
//!   without the check `s` and `s + r` would both verify and a nullifier could be spent
//!   twice;
//! * `A.y >= q` is refused explicitly, because `A` is negated in the contract and `q - y`
//!   of an unreduced `y` wraps to a different value instead of failing;
//! * every other coordinate goes to a precompile untouched, and those fail on a coordinate
//!   `>= q`, a point off the curve, or (for `0x08`) a G2 point outside the subgroup;
//! * a chain without the precompiles: a call to an empty account succeeds with no output,
//!   which would leave the pairing's input word to be read as its answer, so every call's
//!   `returndatasize` is checked and the pairing's word must be exactly 1. snarkjs' contract
//!   checks neither.
//!
//! G2 coordinates are passed imaginary part first, EIP-197's order, which is also the
//! order `soliditycalldata` writes `_pB` in. The verification key's own G2 points are
//! emitted in that order, the reverse of the `[c0, c1]` of `verification_key.json`.
//!
//! With `nPublic == 0` the signature above would carry a `uint[0]`, which solc rejects, so
//! the parameter is dropped and the contract takes the three proof points alone.
//!
//! Constants are read from inline assembly, which solc accepts from 0.6.x on, so the
//! pragma's lower bound holds; the output is checked to compile on 0.6.12 and 0.8.20.
//!
//! A BLS12-381 key gets its own contract, on the EIP-2537 precompiles (live on mainnet
//! since Pectra, May 2025); see [`render_bls12_381`].

use std::fmt::Write as _;
use std::path::Path;

use snarkrs_field::{BigInteger, Fq, Fr, G1Affine, G2Affine, PrimeField};
use snarkrs_formats::binfile::BinFile;

use crate::setup::{S_HEADER, S_IC, ZKEY_MAX_VERSION};
use crate::{CeremonyCurve, CeremonyError, Groth16Header, Groth16HeaderOf, SG1};

/// The verifier contract's source for the zkey at `zkey`. Backs `snarkjs zkey export
/// solidityverifier`.
///
/// A BN254 key gets the EIP-196/197 contract above. A BLS12-381 key gets
/// [`render_bls12_381`]'s, where snarkjs renders its BN254 template for it anyway and
/// writes a contract that cannot verify anything.
///
/// A key with `gamma_g2 == delta_g2`, no phase-2 contribution, is refused
/// ([`snarkrs_formats::unblinded_export_error`]): its contract accepts `A = alpha`,
/// `B = beta`, `C = -L` for any public input. snarkjs writes it anyway.
pub fn solidity_verifier(zkey: &Path) -> Result<String, CeremonyError> {
    contract(zkey, false)
}

/// [`solidity_verifier`] without the `gamma_g2 != delta_g2` refusal, for a development
/// key. Anyone can forge a proof the contract accepts.
pub fn solidity_verifier_allowing_unblinded(zkey: &Path) -> Result<String, CeremonyError> {
    contract(zkey, true)
}

fn contract(zkey: &Path, allow_unblinded: bool) -> Result<String, CeremonyError> {
    let curve = snarkrs_formats::probe::zkey_curve(zkey)?;
    if curve == snarkrs_field::CurveId::Bls12_381 {
        return solidity_verifier_bls12_381(zkey, allow_unblinded);
    }
    if curve != snarkrs_field::CurveId::Bn254 {
        return Err(CeremonyError::BadParams(format!(
            "no Solidity verifier for a {curve} key"
        )));
    }
    let file = BinFile::open(zkey, b"zkey", ZKEY_MAX_VERSION)?;
    crate::contribute::check_protocol(&file)?;
    let header = Groth16Header::read(file.unique_section(S_HEADER)?)?;
    if !allow_unblinded {
        header.check_blinded()?;
    }
    let ic_bytes = file.unique_section(S_IC)?;
    let n_ic = header.n_public as usize + 1;
    snarkrs_formats::binfile::expect_records(ic_bytes, n_ic, SG1, S_IC)?;
    let ic = ic_bytes
        .as_chunks::<SG1>()
        .0
        .iter()
        .map(|b| snarkrs_formats::binfile::g1(b))
        .collect::<Result<Vec<_>, _>>()?;
    check_export_points(&header, &ic)?;
    Ok(render(&header, &ic))
}

/// The loader's gates for a verifier export ([`snarkrs_formats::ProvingKey::load`]): none
/// of the six header points at infinity, and every IC point on the curve and in the
/// order-r subgroup. [`Groth16HeaderOf::read`] has already checked the header points'
/// curve and subgroup. A verifier exported without them can be given a key the loader
/// refuses: with `alpha_1` at infinity a contract accepts `A = vk_x`, `B = gamma_2`,
/// `C = 0` for any public input.
pub(crate) fn check_export_points<C: CeremonyCurve>(
    header: &Groth16HeaderOf<C>,
    ic: &[C::G1Affine],
) -> Result<(), CeremonyError> {
    use snarkrs_field::AffineRepr;
    for (zero, what) in [
        (header.alpha_g1.is_zero(), "alpha_g1"),
        (header.beta_g1.is_zero(), "beta_g1"),
        (header.beta_g2.is_zero(), "beta_g2"),
        (header.gamma_g2.is_zero(), "gamma_g2"),
        (header.delta_g1.is_zero(), "delta_g1"),
        (header.delta_g2.is_zero(), "delta_g2"),
    ] {
        if zero {
            return Err(CeremonyError::malformed(
                S_HEADER,
                format!(
                    "{what} is the point at infinity, which no honest setup produces; no \
                     verifier is exported from this key"
                ),
            ));
        }
    }
    match C::first_unsafe_g1(ic) {
        None => Ok(()),
        Some(i) => Err(CeremonyError::malformed(
            S_IC,
            format!("IC point {i} is off the curve or outside the order-r subgroup"),
        )),
    }
}

/// [`solidity_verifier`] written to `out`. Backs `snarkjs zkey export solidityverifier`.
pub fn export_solidity_verifier(zkey: &Path, out: &Path) -> Result<(), CeremonyError> {
    let source = solidity_verifier(zkey)?;
    crate::write::staged(out, |stage| Ok(std::fs::write(stage, source)?))
}

/// [`solidity_verifier_allowing_unblinded`] written to `out`.
pub fn export_solidity_verifier_allowing_unblinded(
    zkey: &Path,
    out: &Path,
) -> Result<(), CeremonyError> {
    let source = solidity_verifier_allowing_unblinded(zkey)?;
    crate::write::staged(out, |stage| Ok(std::fs::write(stage, source)?))
}

/// The identity is `(0, 0)` to the precompiles, which is also arkworks' affine zero.
fn g1_words(p: &G1Affine) -> [String; 2] {
    if p.infinity {
        ["0".into(), "0".into()]
    } else {
        [p.x.to_string(), p.y.to_string()]
    }
}

/// `x_im, x_re, y_im, y_re`, EIP-197's word order.
fn g2_words(p: &G2Affine) -> [String; 4] {
    if p.infinity {
        ["0".into(), "0".into(), "0".into(), "0".into()]
    } else {
        [
            p.x.c1.to_string(),
            p.x.c0.to_string(),
            p.y.c1.to_string(),
            p.y.c0.to_string(),
        ]
    }
}

fn modulus<F: PrimeField>() -> String {
    // `MODULUS` is a `BigInt`, whose `Display` is decimal.
    F::MODULUS.to_string()
}

fn render(h: &Groth16Header, ic: &[G1Affine]) -> String {
    let n = h.n_public as usize;
    let mut s = String::new();
    let w = &mut s;

    // Every `writeln!` below targets a `String`, which cannot fail.
    macro_rules! line {
        ($($t:tt)*) => { writeln!(w, $($t)*).unwrap() };
    }

    line!("// SPDX-License-Identifier: MIT");
    line!("//");
    line!("// Groth16 verifier over BN254, generated from a zkey by snarkrs. It checks");
    line!("// e(-A, B) e(alpha, beta) e(vk_x, gamma) e(C, delta) == 1 with the EIP-196 and");
    line!("// EIP-197 precompiles, where vk_x = IC[0] + sum pubSignals[i] IC[i + 1].");
    line!();
    line!("pragma solidity >=0.7.0 <0.9.0;");
    line!();
    line!("contract Groth16Verifier {{");
    line!("    // Scalar field order; every public signal must be below it.");
    line!("    uint256 constant R = {};", modulus::<Fr>());
    line!("    // Base field order.");
    line!("    uint256 constant Q = {};", modulus::<Fq>());
    line!();
    line!("    // G1 points are (x, y). G2 points are (x_im, x_re, y_im, y_re), EIP-197 order.");
    let [ax, ay] = g1_words(&h.alpha_g1);
    line!("    uint256 constant ALPHA_X = {ax};");
    line!("    uint256 constant ALPHA_Y = {ay};");
    for (name, p) in [
        ("BETA", &h.beta_g2),
        ("GAMMA", &h.gamma_g2),
        ("DELTA", &h.delta_g2),
    ] {
        let [x1, x0, y1, y0] = g2_words(p);
        line!("    uint256 constant {name}_X1 = {x1};");
        line!("    uint256 constant {name}_X0 = {x0};");
        line!("    uint256 constant {name}_Y1 = {y1};");
        line!("    uint256 constant {name}_Y0 = {y0};");
    }
    line!();
    for (i, p) in ic.iter().enumerate() {
        let [x, y] = g1_words(p);
        line!("    uint256 constant IC{i}_X = {x};");
        line!("    uint256 constant IC{i}_Y = {y};");
    }
    line!();

    let pub_param = if n == 0 {
        String::new()
    } else {
        format!(", uint[{n}] calldata _pubSignals")
    };
    line!("    function verifyProof(uint[2] calldata _pA, uint[2][2] calldata _pB, uint[2] calldata _pC{pub_param}) public view returns (bool valid) {{");
    line!("        assembly {{");
    line!("            // Scratch past the free memory pointer; nothing is allocated after it.");
    line!("            let p := mload(0x40)");
    line!("            let ok := 1");
    line!();
    line!("            // vk_x accumulates at p. Each term is ecMul'd at p + 0x40 and then");
    line!("            // ecAdd'ed onto (p, p + 0x20), so the two calls share one buffer.");
    line!("            mstore(p, IC0_X)");
    line!("            mstore(add(p, 0x20), IC0_Y)");
    for i in 0..n {
        line!("            {{");
        line!(
            "                let s := calldataload(add(_pubSignals, {:#x}))",
            32 * i
        );
        line!("                ok := and(ok, lt(s, R))");
        line!("                mstore(add(p, 0x40), IC{}_X)", i + 1);
        line!("                mstore(add(p, 0x60), IC{}_Y)", i + 1);
        line!("                mstore(add(p, 0x80), s)");
        line!("                ok := and(ok, staticcall(gas(), 0x07, add(p, 0x40), 0x60, add(p, 0x40), 0x40))");
        line!("                ok := and(ok, eq(returndatasize(), 0x40))");
        line!("                ok := and(ok, staticcall(gas(), 0x06, p, 0x80, p, 0x40))");
        line!("                ok := and(ok, eq(returndatasize(), 0x40))");
        line!("            }}");
    }
    line!();
    line!("            // Four (G1, G2) pairs of 0xc0 bytes each, starting with (vk_x, gamma)");
    line!("            // since vk_x is already at p.");
    line!("            mstore(add(p, 0x40), GAMMA_X1)");
    line!("            mstore(add(p, 0x60), GAMMA_X0)");
    line!("            mstore(add(p, 0x80), GAMMA_Y1)");
    line!("            mstore(add(p, 0xa0), GAMMA_Y0)");
    line!();
    line!("            // (-A, B). Negation is q - y, so y itself must be reduced; the");
    line!("            // identity (0, 0) stays (0, 0).");
    line!("            let ay := calldataload(add(_pA, 0x20))");
    line!("            ok := and(ok, lt(ay, Q))");
    line!("            mstore(add(p, 0xc0), calldataload(_pA))");
    line!("            mstore(add(p, 0xe0), mod(sub(Q, ay), Q))");
    line!("            calldatacopy(add(p, 0x100), _pB, 0x80)");
    line!();
    line!("            // (alpha, beta)");
    line!("            mstore(add(p, 0x180), ALPHA_X)");
    line!("            mstore(add(p, 0x1a0), ALPHA_Y)");
    line!("            mstore(add(p, 0x1c0), BETA_X1)");
    line!("            mstore(add(p, 0x1e0), BETA_X0)");
    line!("            mstore(add(p, 0x200), BETA_Y1)");
    line!("            mstore(add(p, 0x220), BETA_Y0)");
    line!();
    line!("            // (C, delta)");
    line!("            calldatacopy(add(p, 0x240), _pC, 0x40)");
    line!("            mstore(add(p, 0x280), DELTA_X1)");
    line!("            mstore(add(p, 0x2a0), DELTA_X0)");
    line!("            mstore(add(p, 0x2c0), DELTA_Y1)");
    line!("            mstore(add(p, 0x2e0), DELTA_Y0)");
    line!();
    line!("            // A precompile that is not there returns nothing and leaves vk_x.x at p.");
    line!("            ok := and(ok, staticcall(gas(), 0x08, p, 0x300, p, 0x20))");
    line!("            ok := and(ok, eq(returndatasize(), 0x20))");
    line!("            valid := and(ok, eq(mload(p), 1))");
    line!("        }}");
    line!("    }}");
    line!("}}");
    s
}

/// The BLS12-381 contract's source for the zkey at `zkey`, which must be on BLS12-381.
fn solidity_verifier_bls12_381(
    zkey: &Path,
    allow_unblinded: bool,
) -> Result<String, CeremonyError> {
    use snarkrs_field::bls12_381::Bls12_381;
    let file = BinFile::open(zkey, b"zkey", ZKEY_MAX_VERSION)?;
    crate::contribute::check_protocol(&file)?;
    let header = Groth16HeaderOf::<Bls12_381>::read(file.unique_section(S_HEADER)?)?;
    if !allow_unblinded {
        header.check_blinded()?;
    }
    let ic_bytes = file.unique_section(S_IC)?;
    let sg1 = <Bls12_381 as CeremonyCurve>::SG1;
    snarkrs_formats::binfile::expect_records(ic_bytes, header.n_public as usize + 1, sg1, S_IC)?;
    let ic = ic_bytes
        .chunks_exact(sg1)
        .map(snarkrs_formats::binfile::g1_of::<Bls12_381>)
        .collect::<Result<Vec<_>, _>>()?;
    check_export_points(&header, &ic)?;
    Ok(render_bls12_381(&header, &ic))
}

/// `0x`-prefixed hex of `b`, every byte kept.
fn hex(b: &[u8]) -> String {
    let mut s = String::from("0x");
    for x in b {
        write!(s, "{x:02x}").unwrap();
    }
    s
}

/// An `Fp` as EIP-2537's 64 bytes, split into the two words that hold them: the high
/// word is 16 zero bytes and the top 16 bytes of the 48-byte value, the low word the
/// rest.
fn bls_fp_words(x: &snarkrs_field::bls12_381::Fq) -> [String; 2] {
    let be = x.into_bigint().to_bytes_be();
    [hex(&be[..16]), hex(&be[16..])]
}

/// `(x_hi, x_lo, y_hi, y_lo)`; the identity is all zero, EIP-2537's encoding of it.
fn bls_g1_words(p: &snarkrs_field::bls12_381::G1Affine) -> Vec<String> {
    if p.infinity {
        return vec!["0".into(); 4];
    }
    [p.x, p.y].iter().flat_map(bls_fp_words).collect()
}

/// `x.c0, x.c1, y.c0, y.c1`, each two words: EIP-2537 puts `c0` first, the order of
/// `verification_key.json` and the reverse of EIP-197's.
fn bls_g2_words(p: &snarkrs_field::bls12_381::G2Affine) -> Vec<String> {
    if p.infinity {
        return vec!["0".into(); 8];
    }
    [p.x.c0, p.x.c1, p.y.c0, p.y.c1]
        .iter()
        .flat_map(bls_fp_words)
        .collect()
}

/// The BLS12-381 verifier, on the EIP-2537 precompiles
/// (<https://eips.ethereum.org/EIPS/eip-2537>): `0x0b` G1ADD, `0x0c` G1MSM and `0x0f`
/// PAIRING_CHECK.
///
/// snarkjs has no BLS12-381 contract, so the interface is this crate's. It keeps the
/// name, the contract name and the argument order of the BN254 one, with each `Fp`
/// coordinate taking two words, EIP-2537's 64-byte encoding as `(hi, lo)`:
///
/// * `verifyProof(uint256[4] calldata _pA, uint256[8] calldata _pB, uint256[4] calldata
///   _pC, uint256[N] calldata _pubSignals) public view returns (bool)`;
/// * `_pA`, `_pC` are `x_hi, x_lo, y_hi, y_lo`, and `_pB` is `x.c0, x.c1, y.c0, y.c1`,
///   each as `hi, lo`. That is `proof.json`'s order with nothing swapped, and the proof
///   points are copied to the precompile as they are.
///
/// The check is `e(A, B) e(alpha, -beta) e(vk_x, -gamma) e(C, -delta) == 1`: the
/// negations fall on verification key constants, so nothing is negated on chain and no
/// coordinate is computed from caller input. `vk_x = IC_0 + MSM(IC_1.., s)` is one
/// G1MSM and one G1ADD, which is cheaper than folding `IC_0` into the MSM with scalar 1
/// for every `nPublic`: a further MSM term costs at least `12000 * 519 / 1000 = 6228`
/// gas, the add 375.
///
/// What is refused, and where (every failure returns `false`, none reverts):
///
/// * a public signal `>= r`, explicitly: G1MSM takes any 32-byte scalar, so `s` and
///   `s + r` would both verify;
/// * a proof coordinate `>= p` or with a nonzero top 16 bytes, a point off the curve,
///   and a point outside the order-r subgroup: all by PAIRING_CHECK, which EIP-2537
///   requires to check encoding, curve and subgroup of every input. A failed precompile
///   burns the gas it was given, as BN254's do;
/// * a chain without EIP-2537: a call to an empty account succeeds with no output, so
///   every call's `returndatasize` is checked and the pairing's word must be exactly 1.
fn render_bls12_381(
    h: &Groth16HeaderOf<snarkrs_field::bls12_381::Bls12_381>,
    ic: &[snarkrs_field::bls12_381::G1Affine],
) -> String {
    use snarkrs_field::bls12_381::Fr;
    let n = h.n_public as usize;
    let mut s = String::new();
    let w = &mut s;

    macro_rules! line {
        ($($t:tt)*) => { writeln!(w, $($t)*).unwrap() };
    }
    // `NAME_{X,Y}_{HI,LO}` for a G1 point.
    let g1 = |w: &mut String, name: &str, p: &snarkrs_field::bls12_381::G1Affine| {
        let v = bls_g1_words(p);
        for (i, part) in ["X_HI", "X_LO", "Y_HI", "Y_LO"].iter().enumerate() {
            writeln!(w, "    uint256 constant {name}_{part} = {};", v[i]).unwrap();
        }
    };
    const G2_PARTS: [&str; 8] = [
        "X0_HI", "X0_LO", "X1_HI", "X1_LO", "Y0_HI", "Y0_LO", "Y1_HI", "Y1_LO",
    ];
    const G1_PARTS: [&str; 4] = ["X_HI", "X_LO", "Y_HI", "Y_LO"];

    line!("// SPDX-License-Identifier: MIT");
    line!("//");
    line!("// Groth16 verifier over BLS12-381, generated from a zkey by snarkrs. It checks");
    line!("// e(A, B) e(alpha, -beta) e(vk_x, -gamma) e(C, -delta) == 1, where");
    line!("// vk_x = IC[0] + sum pubSignals[i] IC[i + 1], with the EIP-2537 precompiles");
    line!("// (https://eips.ethereum.org/EIPS/eip-2537, live on Ethereum mainnet since the");
    line!("// Pectra upgrade): 0x0b G1ADD, 0x0c G1MSM, 0x0f PAIRING_CHECK.");
    line!("//");
    line!("// Every Fp is EIP-2537's 64 bytes as two words, (hi, lo). _pA and _pC are");
    line!("// (x, y); _pB is (x.c0, x.c1, y.c0, y.c1), proof.json's order. The pairing");
    line!("// precompile rejects a coordinate >= p, a point off the curve or outside the");
    line!("// subgroup; that, a public signal >= r, and a chain without the precompiles all");
    line!("// return false.");
    line!();
    line!("pragma solidity >=0.7.0 <0.9.0;");
    line!();
    line!("contract Groth16Verifier {{");
    line!("    // Scalar field order; every public signal must be below it.");
    line!(
        "    uint256 constant R = {};",
        hex(&Fr::MODULUS.to_bytes_be())
    );
    line!();
    line!("    // alpha, then beta, gamma and delta negated.");
    g1(w, "ALPHA", &h.alpha_g1);
    for (name, p) in [
        ("NEG_BETA", &h.beta_g2),
        ("NEG_GAMMA", &h.gamma_g2),
        ("NEG_DELTA", &h.delta_g2),
    ] {
        let v = bls_g2_words(&-*p);
        for (part, x) in G2_PARTS.iter().zip(&v) {
            line!("    uint256 constant {name}_{part} = {x};");
        }
    }
    line!();
    for (i, p) in ic.iter().enumerate() {
        g1(w, &format!("IC{i}"), p);
    }
    line!();

    let pub_param = if n == 0 {
        String::new()
    } else {
        format!(", uint256[{n}] calldata _pubSignals")
    };
    line!("    function verifyProof(uint256[4] calldata _pA, uint256[8] calldata _pB, uint256[4] calldata _pC{pub_param}) public view returns (bool valid) {{");
    line!("        assembly {{");
    line!("            // Scratch past the free memory pointer; nothing is allocated after it.");
    line!("            // Four (G1, G2) pairs of 0x180 bytes each, then the MSM's input at q.");
    line!("            let p := mload(0x40)");
    line!("            let q := add(p, 0x600)");
    line!("            let ok := 1");
    line!();
    let store = |w: &mut String, at: usize, name: &str, parts: &[&str]| {
        for (k, part) in parts.iter().enumerate() {
            writeln!(
                w,
                "            mstore(add(p, {:#x}), {name}_{part})",
                at + 32 * k
            )
            .unwrap();
        }
    };
    if n == 0 {
        line!("            // vk_x is IC0 alone.");
        store(w, 0x300, "IC0", &G1_PARTS);
    } else {
        line!(
            "            // vk_x: G1MSM over (IC[i + 1], pubSignals[i]) at q, 0xa0 bytes a term,"
        );
        line!("            // then G1ADD of IC0 onto its result, written into pair 2.");
        for i in 0..n {
            let at = 0xa0 * i;
            for (k, part) in G1_PARTS.iter().enumerate() {
                let dst = match at + 32 * k {
                    0 => "q".to_owned(),
                    off => format!("add(q, {off:#x})"),
                };
                line!("            mstore({dst}, IC{}_{part})", i + 1);
            }
            line!("            {{");
            line!(
                "                let s := calldataload(add(_pubSignals, {:#x}))",
                32 * i
            );
            line!("                ok := and(ok, lt(s, R))");
            line!("                mstore(add(q, {:#x}), s)", at + 0x80);
            line!("            }}");
        }
        line!(
            "            ok := and(ok, staticcall(gas(), 0x0c, q, {:#x}, q, 0x80))",
            0xa0 * n
        );
        line!("            ok := and(ok, eq(returndatasize(), 0x80))");
        for (k, part) in G1_PARTS.iter().enumerate() {
            line!(
                "            mstore(add(q, {:#x}), IC0_{part})",
                0x80 + 32 * k
            );
        }
        line!("            ok := and(ok, staticcall(gas(), 0x0b, q, 0x100, add(p, 0x300), 0x80))");
        line!("            ok := and(ok, eq(returndatasize(), 0x80))");
    }
    line!();
    line!("            // (A, B), as the caller encoded them");
    line!("            calldatacopy(p, _pA, 0x80)");
    line!("            calldatacopy(add(p, 0x80), _pB, 0x100)");
    line!();
    line!("            // (alpha, -beta)");
    store(w, 0x180, "ALPHA", &G1_PARTS);
    store(w, 0x200, "NEG_BETA", &G2_PARTS);
    line!();
    line!("            // (vk_x, -gamma)");
    store(w, 0x380, "NEG_GAMMA", &G2_PARTS);
    line!();
    line!("            // (C, -delta)");
    line!("            calldatacopy(add(p, 0x480), _pC, 0x80)");
    store(w, 0x500, "NEG_DELTA", &G2_PARTS);
    line!();
    line!("            // The result word is cleared first, so a call that writes nothing");
    line!("            // cannot leave A.x behind to be read as the answer.");
    line!("            mstore(q, 0)");
    line!("            ok := and(ok, staticcall(gas(), 0x0f, p, 0x600, q, 0x20))");
    line!("            ok := and(ok, eq(returndatasize(), 0x20))");
    line!("            valid := and(ok, eq(mload(q), 1))");
    line!("        }}");
    line!("    }}");
    line!("}}");
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::AffineRepr;

    /// The moduli are what the range checks compare against, so they are pinned to the
    /// published BN254 values rather than trusted to `Display`.
    #[test]
    fn the_moduli_are_bn254s_in_decimal() {
        assert_eq!(
            modulus::<Fr>(),
            "21888242871839275222246405745257275088548364400416034343698204186575808495617"
        );
        assert_eq!(
            modulus::<Fq>(),
            "21888242871839275222246405745257275088696311157297823662689037894645226208583"
        );
    }

    /// EIP-197 takes the imaginary half first, the reverse of arkworks' `(c0, c1)`.
    #[test]
    fn g2_words_put_the_imaginary_half_first() {
        let g = G2Affine::generator();
        assert_eq!(
            g2_words(&g),
            [
                g.x.c1.to_string(),
                g.x.c0.to_string(),
                g.y.c1.to_string(),
                g.y.c0.to_string()
            ]
        );
    }

    /// `uint[0]` does not compile, so a key with no public signals drops the parameter,
    /// and its IC is the single constant term.
    #[test]
    fn no_public_signals_drops_the_parameter() {
        let g1 = G1Affine::generator();
        let g2 = G2Affine::generator();
        let h = Groth16Header {
            n_vars: 1,
            n_public: 0,
            domain_size: 1,
            alpha_g1: g1,
            beta_g1: g1,
            beta_g2: g2,
            gamma_g2: g2,
            delta_g1: g1,
            delta_g2: g2,
        };
        let src = render(&h, &[g1]);
        assert!(src.contains("uint[2] calldata _pC) public view returns (bool valid)"));
        assert!(!src.contains("_pubSignals"));
        assert!(!src.contains("IC1_X"));
    }

    /// groth16-soundness-3: on a chain without a precompile the call succeeds with no
    /// output, so every call's output length is checked and the pairing's word compared to
    /// 1, as the BLS12-381 contract does.
    #[test]
    fn every_precompile_call_checks_its_output_length() {
        let g1 = G1Affine::generator();
        let g2 = G2Affine::generator();
        let h = Groth16Header {
            n_vars: 4,
            n_public: 2,
            domain_size: 4,
            alpha_g1: g1,
            beta_g1: g1,
            beta_g2: g2,
            gamma_g2: g2,
            delta_g1: g1,
            delta_g2: g2,
        };
        let src = render(&h, &[g1, g1, g1]);
        let lines: Vec<&str> = src.lines().map(str::trim).collect();
        let calls: Vec<usize> = (0..lines.len())
            .filter(|&i| lines[i].contains("staticcall("))
            .collect();
        assert_eq!(calls.len(), 2 * 2 + 1);
        for i in calls {
            let len = if lines[i].contains("0x08") {
                "0x20"
            } else {
                "0x40"
            };
            assert_eq!(
                lines[i + 1],
                format!("ok := and(ok, eq(returndatasize(), {len}))"),
                "{}",
                lines[i]
            );
        }
        assert!(src.contains("valid := and(ok, eq(mload(p), 1))"));
    }

    /// r is what the range check compares against, so it is pinned to the published
    /// BLS12-381 value, and each `Fp` splits at bit 256 into 64 hex digits of `lo`.
    #[test]
    fn bls12_381_r_and_the_fp_split() {
        use snarkrs_field::bls12_381::{Fq, Fr};
        use snarkrs_field::Field;
        assert_eq!(
            hex(&Fr::MODULUS.to_bytes_be()),
            "0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001"
        );
        let x = Fq::from(1u64) + Fq::from(2u64).pow([256u64]) * Fq::from(3u64);
        assert_eq!(
            bls_fp_words(&x),
            [format!("0x{:032x}", 3), format!("0x{:064x}", 1),]
        );
    }

    /// EIP-2537 takes `c0` first, the reverse of EIP-197.
    #[test]
    fn bls12_381_g2_words_put_c0_first() {
        use snarkrs_field::bls12_381::G2Affine;
        let g = G2Affine::generator();
        let w = bls_g2_words(&g);
        assert_eq!(w[..2], bls_fp_words(&g.x.c0));
        assert_eq!(w[2..4], bls_fp_words(&g.x.c1));
        assert_eq!(w[4..6], bls_fp_words(&g.y.c0));
        assert_eq!(w[6..], bls_fp_words(&g.y.c1));
        assert_eq!(bls_g2_words(&G2Affine::zero()), vec!["0"; 8]);
    }

    /// With no public signals there is no MSM: vk_x is IC0, stored straight into pair 2.
    #[test]
    fn bls12_381_no_public_signals_drops_the_parameter_and_the_msm() {
        use snarkrs_field::bls12_381::{G1Affine, G2Affine};
        let g1 = G1Affine::generator();
        let g2 = G2Affine::generator();
        let h = Groth16HeaderOf {
            n_vars: 1,
            n_public: 0,
            domain_size: 1,
            alpha_g1: g1,
            beta_g1: g1,
            beta_g2: g2,
            gamma_g2: g2,
            delta_g1: g1,
            delta_g2: g2,
        };
        let src = render_bls12_381(&h, &[g1]);
        assert!(src.contains("uint256[4] calldata _pC) public view returns (bool valid)"));
        assert!(!src.contains("_pubSignals"));
        assert!(!src.contains("staticcall(gas(), 0x0c"));
        assert!(src.contains("mstore(add(p, 0x300), IC0_X_HI)"));
    }
}
