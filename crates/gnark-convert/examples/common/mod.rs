//! What the examples share: the `--curve` flag of the ones whose inputs do not say which
//! curve they are on.

use snarkrs_field::CurveId;

/// Takes `--curve <name>` out of `args`, wherever it is, folded as snarkjs folds curve
/// names (`bn128`, `bls12381`, `bls12-381`, ...). BN254 without it.
pub fn curve_flag(args: &mut Vec<String>) -> Result<CurveId, String> {
    let Some(i) = args.iter().position(|a| a == "--curve") else {
        return Ok(CurveId::Bn254);
    };
    if i + 1 == args.len() {
        return Err("--curve takes a name".into());
    }
    let name = args.drain(i..i + 2).nth(1).expect("two arguments");
    CurveId::from_snarkjs_name(&name).ok_or(format!("curve not supported: {name}"))
}
