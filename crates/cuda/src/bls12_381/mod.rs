//! The CUDA prover for BLS12-381: stages 0 to 9 on this curve's own kernels.
//!
//! Beside the BN254 backend rather than inside it, the way `snarkrs_metal::bls12_381` sits
//! beside BN254 Metal. Nothing BN254 runs is changed: the kernels here are new CUDA over the
//! field and point code `snarkrs_gpu_layout`'s emitter generates (`bls12_381::emit`,
//! `Dialect::Cuda`, bit-equal to the CPU raw layer), compiled by NVRTC as one unit of their
//! own, and the Rust drives them through this crate's context, compile cache and driver
//! error mapping (`crate::context`) without editing it.
//!
//! - [`stages`]: the CSR gather, the three coset transforms over snarkjs' `5^t` roots and
//!   `H = A*B - C` fused into the last store, written in standard form straight into the
//!   MSM's scalar buffer.
//! - [`msm`]: Pippenger over G1 and G2. A counting sort of signed-digit entries by bucket,
//!   a segmented accumulation, a merge of the slices' head runs and the per-window
//!   reduction, all on the device; the host adds a few hundred window partials and runs
//!   Horner. Scalars 0 and 1 never reach a bucket; repeated witness values are summed first;
//!   every MSM over one witness plan shares its counting sort and its launches.
//! - [`ceremony`]: the two ceremony seams, `BlsMsmBackend` on the same Pippenger and
//!   `BlsGroupFft` on `kernels/bls12_381/fft.cu`, the group inverse FFT of `ptau prepare`.
//! - [`backend`]: `Backend` / `PreparedCircuit<Bls12_381>`. B in G2 is split: the CPU
//!   (`snarkrs_msm::bls12_381`'s GLV Pippenger) takes the bases below a share the proofs
//!   steer, the GPU the rest beside everything else.
//!
//! The kernels are the BLS Metal backend's, kernel for kernel; what is CUDA's own is the
//! code shape. Point operations are out-of-line functions (`__noinline__`) unless
//! `G16_BLS_CUDA_PT=inline`, and the emitted Fq multiply is rolled over its 12 outer words
//! unless `G16_BLS_FQ_MUL=unrolled`: fully inlined straight-line 12-limb code is tens of
//! MB of PTX, and NVRTC plus the driver JIT pay for every byte of it on a cold box.

pub mod backend;
pub mod ceremony;
pub mod msm;
pub mod stages;
#[cfg(test)]
mod tests;

pub use backend::{BlsCudaBackend, BlsCudaCircuit};
pub use ceremony::BlsCudaCeremony;

use snarkrs_gpu_layout::bls12_381::emit::{self, complete, Dialect, Group, Options};

/// Stages 0 to 4 over BLS Fr. Needs the emitted field prelude in front.
pub const STAGES_CU: &str = include_str!("../kernels/bls12_381/stages.cu");
/// Stages 5 to 9 over BLS G1 (and G2). Needs the emitted field and curve preludes in front.
pub const MSM_CU: &str = include_str!("../kernels/bls12_381/msm.cu");
/// The ceremony's group FFT over G1 (and G2). Needs [`MSM_CU`] in front.
pub const FFT_CU: &str = include_str!("../kernels/bls12_381/fft.cu");

/// The secret key scale of the ceremony's contributions. Needs the emitted field, each
/// group's curve and its complete formulas in front; a unit of its own
/// ([`source_secret`]).
pub const SECRET_CU: &str = include_str!("../kernels/bls12_381/secret.cu");

/// The name every BLS12-381 CUDA circuit and error carries.
pub const NAME: &str = "bls-cuda";

/// The emitter options this backend compiles with: [`Options::from_env`] for CUDA, with the
/// Fq multiply rolled unless `G16_BLS_FQ_MUL` says otherwise.
pub fn options() -> Options {
    let mut o = Options::from_env(Dialect::Cuda);
    if std::env::var_os("G16_BLS_FQ_MUL").is_none() {
        o.fq_mul_rolled = true;
    }
    o
}

/// The whole BLS12-381 unit as one NVRTC translation unit: the emitted field and point code
/// (with `G16_BLS_POINT_STYLE` and friends applied), the stage and MSM kernels. G2 only
/// when `g2`: without it stage 6 runs wholly on the CPU. `inline` inlines every point
/// operation at its call site instead of calling one out-of-line copy.
pub fn source(o: &Options, g2: bool, inline: bool) -> String {
    source_with(o, g2, inline, false)
}

/// [`source`], and with `constant` the constant-work unit: the complete projective
/// formulas (`emit::complete`) and the kernels of `G16_BLS_MSM_CONSTANT` too. Only
/// [`BlsCudaBackend::constant_work`] compiles it, so the variable unit carries none of it.
pub fn source_with(o: &Options, g2: bool, inline: bool, constant: bool) -> String {
    let mut s = String::from("typedef unsigned int u32;\n");
    if inline {
        s.push_str("#define G16_BLS_PT_INLINE 1\n");
    }
    if g2 {
        s.push_str("#define G16_BLS_MSM_G2 1\n");
    }
    if constant {
        s.push_str("#define G16_BLS_MSM_CONSTANT 1\n");
    }
    s.push_str(&emit::field(Dialect::Cuda, o));
    s.push_str(&emit::curve(Dialect::Cuda, o, Group::G1));
    if constant {
        s.push_str(&complete::emit(Dialect::Cuda, Group::G1));
    }
    if g2 {
        s.push_str(&emit::curve(Dialect::Cuda, o, Group::G2));
        if constant {
            s.push_str(&complete::emit(Dialect::Cuda, Group::G2));
        }
    }
    format!("{s}\n{STAGES_CU}\n{MSM_CU}\n{FFT_CU}\n")
}

/// The secret key scale's unit: the emitted field, each group's curve and complete
/// projective formulas, and [`SECRET_CU`]. G2 only when `g2`, as [`source`].
pub fn source_secret(o: &Options, g2: bool) -> String {
    let mut s = String::from("typedef unsigned int u32;\n");
    if g2 {
        s.push_str("#define G16_BLS_SEC_G2 1\n");
    }
    s.push_str(&emit::field(Dialect::Cuda, o));
    for g in [Group::G1, Group::G2] {
        if g == Group::G1 || g2 {
            s.push_str(&emit::curve(Dialect::Cuda, o, g));
            s.push_str(&complete::emit(Dialect::Cuda, g));
        }
    }
    format!("{s}\n{SECRET_CU}\n")
}

/// `G16_BLS_CUDA_PT=inline`: the point operations inlined at every call site.
pub fn inline_points() -> bool {
    match std::env::var("G16_BLS_CUDA_PT").as_deref() {
        Err(_) | Ok("call") => false,
        Ok("inline") => true,
        Ok(v) => panic!("G16_BLS_CUDA_PT={v}: expected call or inline"),
    }
}

pub(crate) fn bad(reason: impl Into<String>) -> snarkrs_groth16::ProveError {
    snarkrs_groth16::ProveError::Backend {
        backend: NAME,
        reason: reason.into(),
    }
}

/// A driver failure, named by the operation, as [`crate::context::drv`] maps it: a device
/// fault ([`snarkrs_groth16::ProveError::Device`]) or this crate's misuse.
pub(crate) fn drv(what: &str, e: cudarc::driver::DriverError) -> snarkrs_groth16::ProveError {
    match crate::context::drv(what, e) {
        snarkrs_groth16::ProveError::Device { kind, reason, .. } => {
            snarkrs_groth16::ProveError::device(NAME, kind, reason)
        }
        snarkrs_groth16::ProveError::Backend { reason, .. } => bad(reason),
        other => other,
    }
}

/// Attempts a proof or a ceremony call gets when a readback fails its checks.
const ATTEMPTS: usize = 2;

/// `f`, run again while it fails with a device error, up to [`ATTEMPTS`] in all; a
/// readback that failed its checks gets a clean re-run. A sticky fault is returned at once,
/// since the context it poisoned fails the next attempt at its first call.
pub(crate) fn with_retry<T>(
    mut f: impl FnMut() -> Result<T, snarkrs_groth16::ProveError>,
) -> Result<T, snarkrs_groth16::ProveError> {
    use snarkrs_groth16::{FaultKind, ProveError};
    let mut last = None;
    for _ in 0..ATTEMPTS {
        match f() {
            Err(e @ ProveError::Device { .. }) if e.fault_kind() != Some(FaultKind::Sticky) => {
                last = Some(e)
            }
            other => return other,
        }
    }
    Err(last.expect("at least one attempt"))
}

/// `buf`'s device address, as the `u64` a kernel's pointer parameter takes. Every launch
/// here goes to one stream, which orders it against the uploads, the other launches and the
/// free of `buf`, so the address is used only while `buf` is alive and nothing needs
/// cudarc's per-buffer event tracking.
pub(crate) fn dptr(
    stream: &cudarc::driver::CudaStream,
    buf: &cudarc::driver::CudaSlice<u32>,
) -> u64 {
    use cudarc::driver::DevicePtr;
    let (p, _sync) = buf.device_ptr(stream);
    p
}

#[cfg(test)]
mod source_tests {
    use super::*;

    /// The unit carries every kernel the host loads, the G2 ones only with G2, and the
    /// inline switch only when asked.
    #[test]
    fn the_unit_carries_its_kernels_and_switches() {
        let o = options();
        let with = source(&o, true, false);
        let without = source(&o, false, true);
        for k in [
            "bls_gather_abc",
            "bls_ntt_pass",
            "bls_msm_scan",
            "bls_gfft_pass_g1",
        ] {
            assert!(with.contains(k) && without.contains(k), "{k}");
        }
        assert!(with.contains("#define G16_BLS_MSM_G2 1"));
        assert!(!without.contains("#define G16_BLS_MSM_G2 1"));
        assert!(without.contains("#define G16_BLS_PT_INLINE 1"));
        assert!(!with.contains("G16_BLS_PT_INLINE 1"));
        assert!(!with.contains("fast_math"));
        assert!(!with.contains("#define G16_BLS_MSM_CONSTANT 1"));
        assert!(!with.contains("struct BlsG1Proj {"));
        let constant = source_with(&o, true, false, true);
        assert!(constant.contains("#define G16_BLS_MSM_CONSTANT 1"));
        assert!(constant.contains("struct BlsG2Proj {"));
        let secret = source_secret(&o, true);
        assert!(secret.contains("bls_sec_mul_g2") && secret.contains("struct BlsG2Proj {"));
        assert!(secret.contains("#define G16_BLS_SEC_G2 1"));
        assert!(!source_secret(&o, false).contains("#define G16_BLS_SEC_G2 1"));
        assert!(!with.contains("bls_sec_mul_g1"));
    }

    /// The unit through a real CUDA front end, to PTX for sm_75 (T4), with an LLVM that has
    /// the NVPTX target: no CUDA toolkit is needed, the few builtins the kernels use are
    /// declared below. It catches what the host type check cannot (the kernel text) before
    /// a GPU is rented. `G16_CUDA_CLANG` names the clang, Homebrew's by default; skipped
    /// when absent. Every option set the backend can compile with goes through.
    #[test]
    fn the_unit_compiles_to_ptx_with_clang() {
        use std::process::Command;
        let clang = std::env::var("G16_CUDA_CLANG")
            .unwrap_or_else(|_| "/opt/homebrew/opt/llvm/bin/clang".into());
        if !std::path::Path::new(&clang).exists() {
            eprintln!("skipped: no NVPTX clang at {clang}");
            return;
        }
        const SHIM: &str = r#"
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __constant__ __attribute__((constant))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
struct __attribute__((aligned(8))) uint2 { unsigned int x, y; };
#define blockIdx_x __nvvm_read_ptx_sreg_ctaid_x()
#define blockDim_x __nvvm_read_ptx_sreg_ntid_x()
#define threadIdx_x __nvvm_read_ptx_sreg_tid_x()
#define gridDim_x __nvvm_read_ptx_sreg_nctaid_x()
#define __syncthreads() __nvvm_bar_sync(0)
__device__ static inline unsigned int atomicAdd(unsigned int* p, unsigned int v) { return __nvvm_atom_add_gen_i((int*)p, (int)v); }
__device__ static inline unsigned int __shfl_down_sync(unsigned int m, unsigned int v, unsigned int d) { return __nvvm_shfl_sync_down_i32(m, v, d, 0x1f); }
__device__ static inline unsigned int __clz(unsigned int x) { return x == 0 ? 32 : __builtin_clz(x); }
__device__ static inline unsigned int __brev(unsigned int x) { return __builtin_bitreverse32(x); }
"#;
        let dir = std::env::temp_dir().join(format!("bls_cuda_ptx_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut o = options();
        for (style, g2, constant) in [
            (emit::PointStyle::Straight, true, false),
            (emit::PointStyle::Microcoded, true, false),
            (emit::PointStyle::Straight, false, false),
            (emit::PointStyle::Straight, true, true),
            (emit::PointStyle::Straight, false, true),
        ] {
            o.point_style = style;
            let text = source_with(&o, g2, false, constant)
                .replace("blockIdx.x", "blockIdx_x")
                .replace("blockDim.x", "blockDim_x")
                .replace("threadIdx.x", "threadIdx_x")
                .replace("gridDim.x", "gridDim_x");
            let tag = format!("{style:?}_{g2}_{constant}").to_lowercase();
            let (src, ptx) = (
                dir.join(format!("{tag}.cu")),
                dir.join(format!("{tag}.ptx")),
            );
            std::fs::write(&src, format!("{SHIM}{text}")).unwrap();
            let t = std::time::Instant::now();
            let out = Command::new(&clang)
                .args(["-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_75"])
                .args(["-nocudainc", "-nocudalib", "-std=c++17", "-O3", "-S"])
                .args(["-Xclang", "-target-feature", "-Xclang", "+ptx70", "-o"])
                .arg(&ptx)
                .arg(&src)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "clang failed on {}:\n{}",
                src.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            let p = std::fs::read_to_string(&ptx).unwrap();
            let mut kernels = vec![
                "bls_gather_abc",
                "bls_rows_abc",
                "bls_ntt_pass",
                "bls_msm_scatter",
            ];
            kernels.extend([
                "bls_msm_segmented_x_g1",
                "bls_msm_reduce_g1",
                "bls_msm_ones_g1",
            ]);
            kernels.extend(["bls_gfft_load_g1", "bls_gfft_pass_g1", "bls_gfft_scale_g1"]);
            if g2 {
                kernels.extend(["bls_msm_presum_g2", "bls_msm_merge_fat_g2"]);
                kernels.extend(["bls_gfft_load_g2", "bls_gfft_pass_g2", "bls_gfft_scale_g2"]);
            }
            if constant {
                kernels.extend([
                    "bls_msm_clear_constant_g1",
                    "bls_msm_segmented_constant_g1",
                    "bls_msm_fold_g1",
                    "bls_msm_reduce_constant_g1",
                ]);
                if g2 {
                    kernels.extend(["bls_msm_segmented_constant_g2", "bls_msm_fold_g2"]);
                }
            }
            for k in kernels {
                assert!(p.contains(&format!(".entry {k}(")), "{tag}: {k} missing");
            }
            assert_eq!(p.contains("bls_msm_reduce_g2"), g2, "{tag}");
            assert_eq!(p.contains("bls_msm_fold_g1"), constant, "{tag}");
            eprintln!(
                "{tag}: PTX {} KiB in {:.1} s",
                p.len() / 1024,
                t.elapsed().as_secs_f64()
            );
        }
        // The secret key scale's unit, with and without G2.
        for g2 in [true, false] {
            let text = source_secret(&options(), g2)
                .replace("blockIdx.x", "blockIdx_x")
                .replace("blockDim.x", "blockDim_x")
                .replace("threadIdx.x", "threadIdx_x");
            let tag = format!("secret_{g2}");
            let (src, ptx) = (
                dir.join(format!("{tag}.cu")),
                dir.join(format!("{tag}.ptx")),
            );
            std::fs::write(&src, format!("{SHIM}{text}")).unwrap();
            let t = std::time::Instant::now();
            let out = Command::new(&clang)
                .args(["-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_75"])
                .args(["-nocudainc", "-nocudalib", "-std=c++17", "-O3", "-S"])
                .args(["-Xclang", "-target-feature", "-Xclang", "+ptx70", "-o"])
                .arg(&ptx)
                .arg(&src)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "clang failed on {}:\n{}",
                src.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            let p = std::fs::read_to_string(&ptx).unwrap();
            assert!(p.contains(".entry bls_sec_mul_g1("), "{tag}");
            assert_eq!(p.contains(".entry bls_sec_mul_g2("), g2, "{tag}");
            eprintln!(
                "{tag}: PTX {} KiB in {:.1} s",
                p.len() / 1024,
                t.elapsed().as_secs_f64()
            );
        }
    }
}
