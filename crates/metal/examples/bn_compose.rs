//! BN254's `groth16 setup` composes on Metal beside the CPU's: each section's wall on
//! each engine, Metal's points held to the CPU's.
//!
//! `cargo run --release -p snarkrs-metal --example bn_compose -- R1CS PTAU [REPS]`
//!
//! A line a section and repeat (default 3), `cpu` and `metal` milliseconds back to back.
//! `G16_METAL_CB_TIMES=1` prints Metal's command buffers, and `G16_METAL_PRODUCTS=0`
//! keeps its ladders on the pool, which is what it did before it had the product kernels.

#[cfg(target_os = "macos")]
mod imp {
    use std::error::Error;
    use std::path::Path;
    use std::time::Instant;

    use snarkrs_ceremony::ptau::Ptau;
    use snarkrs_ceremony::r1cs::R1cs;
    use snarkrs_ceremony::setup::{
        compose_points_g1, compose_points_g2, process_constraints, LagrangeBlocks,
    };
    use snarkrs_field::Bn254;
    use snarkrs_metal::MetalMsmBackend;
    use snarkrs_msm::{CpuMsm, MsmBackend};

    pub fn main() -> Result<(), Box<dyn Error>> {
        let usage = "usage: bn_compose R1CS PTAU [REPS]";
        let mut args = std::env::args().skip(1);
        let r1cs_path = args.next().ok_or(usage)?;
        let ptau_path = args.next().ok_or(usage)?;
        let reps: usize = args.next().map_or(Ok(3), |a| a.parse())?;
        let cpu = CpuMsm::new();
        let metal = MetalMsmBackend::new()?;
        let ptau = Ptau::<Bn254>::open(Path::new(&ptau_path))?;
        let r1cs = R1cs::<Bn254>::open(Path::new(&r1cs_path))?;
        let domain = r1cs.header().domain_size();
        let acc = process_constraints(&r1cs, domain)?;
        let bases = LagrangeBlocks::read(&ptau, domain)?;
        // The first call starts the kernels' compile; a cached one is ready in milliseconds.
        let waited = Instant::now();
        while metal.products().is_none() && waited.elapsed().as_secs() < 5 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        println!(
            "product kernels {} after {:.1} ms",
            if metal.products().is_some() {
                "ready"
            } else {
                "absent"
            },
            waited.elapsed().as_secs_f64() * 1e3
        );
        let engines: [(&str, &dyn MsmBackend); 2] = [("cpu", &cpu), ("metal", &metal)];
        for rep in 0..reps {
            for (name, slots) in [
                ("ic", acc.ic()),
                ("c", acc.c()),
                ("a", acc.a.all()),
                ("b1", acc.b.all()),
            ] {
                let mut line = format!("{name} {rep}:");
                let mut want = None;
                for (engine, msm) in engines {
                    let t = Instant::now();
                    let pts = compose_points_g1(slots, &bases, &r1cs, msm)?;
                    line += &format!(" {engine} {:.1}", t.elapsed().as_secs_f64() * 1e3);
                    if *want.get_or_insert_with(|| pts.clone()) != pts {
                        return Err(format!("{name}: {engine}'s points are not the cpu's").into());
                    }
                }
                println!("{line}");
            }
            let mut line = format!("b2 {rep}:");
            let mut want = None;
            for (engine, msm) in engines {
                let t = Instant::now();
                let pts = compose_points_g2(acc.b.all(), &bases, &r1cs, msm)?;
                line += &format!(" {engine} {:.1}", t.elapsed().as_secs_f64() * 1e3);
                if *want.get_or_insert_with(|| pts.clone()) != pts {
                    return Err(format!("b2: {engine}'s points are not the cpu's").into());
                }
            }
            println!("{line}");
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "macos")]
    imp::main()?;
    Ok(())
}
