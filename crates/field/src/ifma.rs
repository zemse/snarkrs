//! Which AVX-512 IFMA kernels run on this machine: one CPU probe, and the environment
//! switches that keep each kernel family on its scalar code for A/B timing in one binary,
//! in one table. `false` for every kernel off x86_64.

#[cfg(target_arch = "x86_64")]
pub mod mont52;

/// A family of IFMA kernels, by the crate and curve it serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// BN254's MSM lanes and batch-affine fills (snarkrs-msm), with no switch.
    Bn254Msm,
    /// BN254's secret GLV ladders (snarkrs-msm): `G16_GLV_SECRET_IFMA=0`, read once a
    /// process.
    Bn254SecretLadder,
    /// BN254's NTT butterflies (snarkrs-ntt): `G16_NTT_IFMA=0`, read at every probe.
    Bn254Ntt,
    /// BLS12-381's MSM fills and subgroup check (snarkrs-msm): `G16_BLS_MSM_IFMA=0`, read
    /// once a process.
    Bls12381Msm,
    /// BLS12-381's GLV ladders (snarkrs-msm), under [`Kernel::Bls12381Msm`]:
    /// `G16_BLS_LADDER_IFMA=0`, read once a process.
    Bls12381Ladder,
    /// BLS12-381's NTT butterflies (snarkrs-ntt): `G16_BLS_NTT_IFMA=0`, read at every
    /// probe.
    Bls12381Ntt,
}

/// A kernel's switch: the variable whose value `0` turns it off, whether it is read once a
/// process or at every probe, and the kernel it runs under.
struct Switch {
    var: Option<&'static str>,
    once: bool,
    under: Option<Kernel>,
}

impl Kernel {
    const fn switch(self) -> Switch {
        let (var, once, under) = match self {
            Kernel::Bn254Msm => (None, false, None),
            Kernel::Bn254SecretLadder => (Some("G16_GLV_SECRET_IFMA"), true, None),
            Kernel::Bn254Ntt => (Some("G16_NTT_IFMA"), false, None),
            Kernel::Bls12381Msm => (Some("G16_BLS_MSM_IFMA"), true, None),
            Kernel::Bls12381Ladder => {
                (Some("G16_BLS_LADDER_IFMA"), true, Some(Kernel::Bls12381Msm))
            }
            Kernel::Bls12381Ntt => (Some("G16_BLS_NTT_IFMA"), false, None),
        };
        Switch { var, once, under }
    }
}

/// Whether the CPU has AVX-512F and AVX-512 IFMA. `is_x86_feature_detected!` caches the
/// probe.
#[inline]
pub fn cpu() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512ifma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether `kernel` runs here: [`cpu`], the kernel it runs under, and its switch not `0`.
pub fn on(kernel: Kernel) -> bool {
    use std::sync::OnceLock;
    static ONCE: [OnceLock<bool>; 6] = [const { OnceLock::new() }; 6];
    let s = kernel.switch();
    let probe = || {
        cpu()
            && s.under.is_none_or(on)
            && s.var
                .is_none_or(|v| std::env::var_os(v).is_none_or(|v| v != "0"))
    };
    if s.once {
        *ONCE[kernel as usize].get_or_init(probe)
    } else {
        probe()
    }
}
