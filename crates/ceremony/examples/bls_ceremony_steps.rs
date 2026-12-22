//! Wall clock of one BLS12-381 ceremony step, in process, with the contributions' entropy
//! pinned so that two builds given the same input write the same file.
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_steps -- STEP ARGS...`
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
use snarkrs_field::bls12_381::Bls12_381;

type C = Bls12_381;

const BEACON: [u8; 32] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32,
];

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let step = args
        .first()
        .ok_or("usage: bls_ceremony_steps STEP ARGS...")?;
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
        _ => return Err(format!("unknown step {step}").into()),
    }
    println!("{step} {:.3}", t.elapsed().as_secs_f64());
    Ok(())
}
