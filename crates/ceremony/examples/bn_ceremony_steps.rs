//! Wall clock of one BN254 ceremony step, in process, with the contributions' entropy
//! pinned so that two builds given the same input write the same file.
//!
//! `cargo run --release -p snarkrs-ceremony --example bn_ceremony_steps -- STEP ARGS...`
//!
//! Steps: `new POWER OUT`, `contribute IN OUT`, `beacon IN OUT`, `prepare IN OUT`,
//! `verify IN`, `setup R1CS PTAU OUT`, `zkey-contribute IN OUT` and
//! `zkey-verify R1CS PTAU ZKEY` (the random check). Prints one `STEP seconds` line.

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use snarkrs_ceremony::contribute::{self, Check};
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{phase1, prepare, setup, CeremonyCurve, ContributionParams};
use snarkrs_field::Bn254;

type C = Bn254;

const BEACON: [u8; 32] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32,
];

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let step = args
        .first()
        .ok_or("usage: bn_ceremony_steps STEP ARGS...")?;
    let arg = |i: usize| -> Result<&Path, Box<dyn Error>> {
        Ok(Path::new(args.get(i).ok_or("missing argument")?))
    };
    let os_bytes: [u8; 64] = std::array::from_fn(|i| i as u8);
    let t = Instant::now();
    match step.as_str() {
        "new" => {
            phase1::ptau_new_of::<C>(args[1].parse()?, arg(2)?)?;
        }
        "contribute" => {
            let params = ContributionParams {
                name: Some("bench".into()),
                ..Default::default()
            };
            phase1::contribute_with_of::<C>(
                arg(1)?,
                arg(2)?,
                params,
                rng_from_entropy_with(&os_bytes, "bench entropy"),
                C::cpu_key_scale(),
            )?;
        }
        "beacon" => {
            phase1::contribute_source_of::<C>(
                arg(1)?,
                arg(2)?,
                Some("bench beacon"),
                KeySource::Beacon {
                    hash: &BEACON,
                    exp: 10,
                },
                C::cpu_key_scale(),
            )?;
        }
        "prepare" => prepare::prepare_phase2_options_of::<C>(
            arg(1)?,
            arg(2)?,
            C::cpu_group_fft(),
            &prepare::PrepareOptions::default(),
        )?,
        "verify" => {
            phase1::verify_options_of::<C>(arg(1)?, &phase1::PtauVerifyOptions::default())?;
        }
        "setup" => {
            setup::setup_options_of::<C>(
                arg(1)?,
                arg(2)?,
                arg(3)?,
                C::cpu_msm().as_ref(),
                &setup::SetupOptions::default(),
            )?;
        }
        "zkey-contribute" => {
            contribute::contribute_source_of::<C>(
                arg(1)?,
                arg(2)?,
                Some("bench"),
                KeySource::Rng(rng_from_entropy_with(&os_bytes, "bench zkey entropy")),
                C::cpu_key_scale(),
            )?;
        }
        "zkey-verify" => {
            let msm = C::cpu_msm();
            contribute::verify_options_of::<C>(
                contribute::ZkeyVerifyFrom::R1cs {
                    r1cs: arg(1)?,
                    setup_msm: msm.as_ref(),
                    trust_ptau: false,
                },
                arg(2)?,
                arg(3)?,
                msm.as_ref(),
                Check::Random,
                &contribute::ZkeyVerifyOptions::default(),
            )?;
        }
        "synth" => synth(args[1].parse()?, arg(2)?),
        _ => return Err(format!("unknown step {step}").into()),
    }
    println!("{step} {:.3}", t.elapsed().as_secs_f64());
    Ok(())
}

/// A BN254 `.r1cs` of `m` constraints with general coefficients (the shape of
/// bls_ceremony_trace's synth).
fn synth(m: usize, out: &Path) {
    use ark_ff::{One, PrimeField, UniformRand};
    use rand_chacha::rand_core::{RngCore, SeedableRng};
    use rand_chacha::ChaCha20Rng as StdRng;
    use snarkrs_ceremony::write::BinFileWriter;
    use snarkrs_field::Fr;
    let (pub_out, pub_in, prv_in) = (1u32, 1u32, 3u32);
    let first = 1 + (pub_out + pub_in + prv_in) as usize;
    let wires = first + m;
    let mut rng = StdRng::seed_from_u64(m as u64);
    let mut w = BinFileWriter::create(out, b"r1cs", 1, 3).expect("create");
    w.start_section(1).unwrap();
    w.write_u32(32).unwrap();
    for limb in Fr::MODULUS.as_ref() {
        w.write_u64(*limb).unwrap();
    }
    for v in [wires as u32, pub_out, pub_in, prv_in] {
        w.write_u32(v).unwrap();
    }
    w.write_u64(wires as u64).unwrap();
    w.write_u32(m as u32).unwrap();
    w.end_section().unwrap();
    w.start_section(2).unwrap();
    let pick = |def: usize, n: usize, rng: &mut StdRng| -> Vec<u32> {
        let lo = def.saturating_sub(64).max(1);
        let mut v: Vec<u32> = Vec::with_capacity(n);
        while v.len() < n.min(def - lo) {
            let x = lo as u32 + (rng.next_u32() % (def - lo) as u32);
            if !v.contains(&x) {
                v.push(x);
            }
        }
        v.sort_unstable();
        v
    };
    for j in 0..m {
        let def = first + j;
        let a = pick(def, 3, &mut rng);
        let b = pick(def, 3, &mut rng);
        let mut terms = vec![0u32];
        terms.extend(a);
        w.write_u32(terms.len() as u32).unwrap();
        for t in terms {
            w.write_u32(t).unwrap();
            w.write_fr_plain_of::<C>(&Fr::rand(&mut rng)).unwrap();
        }
        w.write_u32(b.len() as u32).unwrap();
        for t in b {
            w.write_u32(t).unwrap();
            w.write_fr_plain_of::<C>(&Fr::rand(&mut rng)).unwrap();
        }
        w.write_u32(1).unwrap();
        w.write_u32((first + j) as u32).unwrap();
        w.write_fr_plain_of::<C>(&Fr::one()).unwrap();
    }
    w.end_section().unwrap();
    w.start_section(3).unwrap();
    for label in 0..wires as u64 {
        w.write_u64(label).unwrap();
    }
    w.end_section().unwrap();
    w.finish().unwrap();
}
