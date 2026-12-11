//! Writes the secret key scale's device sources as the backends assemble them, for the
//! constant-time audit in `security/README.md`: `secret.metal`
//! (`snarkrs_metal::bls12_381::ceremony::secret::source`, less the seal) and `secret.cu`
//! (`snarkrs_cuda::bls12_381::source_secret` with G2). `gpu_source.sh` runs it as an example
//! of `snarkrs-gpu-layout`, which owns the emitter.
//!
//! Usage: `ct_audit_gpu_source <repo root> <out dir>`

use snarkrs_gpu_layout::bls12_381::emit::{self, complete, Dialect, Group, Options};

fn main() {
    let mut args = std::env::args().skip(1);
    let root = std::path::PathBuf::from(args.next().expect("repo root"));
    let out = std::path::PathBuf::from(args.next().expect("out dir"));
    let read = |p: &str| std::fs::read_to_string(root.join(p)).expect(p);

    let o = Options::from_env(Dialect::Msl);
    let mut s = emit::field(Dialect::Msl, &o);
    for g in [Group::G1, Group::G2] {
        s.push_str(&emit::curve(Dialect::Msl, &o, g));
        s.push_str(&complete::emit(Dialect::Msl, g));
    }
    s.push('\n');
    s.push_str(&read(
        "crates/metal/src/shaders/bls12_381/ceremony_secret.metal",
    ));
    std::fs::write(out.join("secret.metal"), s).expect("secret.metal");

    // `snarkrs_cuda::bls12_381::options`: the rolled Fq product unless the variable says.
    let mut o = Options::from_env(Dialect::Cuda);
    if std::env::var_os("G16_BLS_FQ_MUL").is_none() {
        o.fq_mul_rolled = true;
    }
    let mut s = String::from("typedef unsigned int u32;\n#define G16_BLS_SEC_G2 1\n");
    s.push_str(&emit::field(Dialect::Cuda, &o));
    for g in [Group::G1, Group::G2] {
        s.push_str(&emit::curve(Dialect::Cuda, &o, g));
        s.push_str(&complete::emit(Dialect::Cuda, g));
    }
    s.push('\n');
    s.push_str(&read("crates/cuda/src/kernels/bls12_381/secret.cu"));
    std::fs::write(out.join("secret.cu"), s).expect("secret.cu");
}
