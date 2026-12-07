//! The emitted CUDA text, run on the host and checked bit for bit against the CPU raw layer.
//!
//! There is no NVIDIA GPU on the development Mac and no nvcc, but the CUDA dialect is plain
//! C++ once `__device__` and friends are defined away, so the system C++ compiler builds the
//! exact text NVRTC would get, every probe entry point included, and runs it over the shared
//! oracle's cases (`emit::probe::cases`). That checks the arithmetic of the CUDA text, both
//! point styles, on edge and random inputs. It does not check anything nvcc-specific, which
//! `cuda_text_compiles_to_ptx` below covers as far as a compile goes when an LLVM with the
//! NVPTX target is present.
//!
//! Skipped, with a message, when there is no `c++` on PATH.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use snarkrs_gpu_layout::bls12_381::emit::probe::{cases, module, PROBES};
use snarkrs_gpu_layout::bls12_381::emit::{Dialect, Options, PointStyle};

const SHIM: &str = r#"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __constant__
#define __global__
struct uint4 { unsigned int x, y, z, w; };
struct Dim3 { unsigned int x; };
static Dim3 blockIdx, blockDim, threadIdx;
"#;

fn driver() -> String {
    let mut s = String::from(
        "typedef void (*Kernel)(const unsigned int*, const unsigned int*, unsigned int*, uint4);\n\
         static Kernel TABLE[] = {\n",
    );
    for p in PROBES {
        s += &format!("    {},\n", p.name);
    }
    s += r#"};
static bool rd(unsigned int* x, size_t n) { return fread(x, 4, n, stdin) == n; }
int main() {
    unsigned int h[6];
    // entry, n, z, a words, b words, out words; then A, then B. Answers O.
    while (rd(h, 6)) {
        std::vector<unsigned int> a(h[3]), b(h[4]), o(h[5], 0xdeadbeefu);
        if (!rd(a.data(), a.size()) || !rd(b.data(), b.size())) return 2;
        uint4 P = { h[1], 0u, h[2], 0u };
        blockDim.x = 1u; threadIdx.x = 0u;
        for (unsigned int g = 0; g < h[1]; g++) {
            blockIdx.x = g;
            TABLE[h[0]](a.data(), b.data(), o.data(), P);
        }
        fwrite(o.data(), 4, o.size(), stdout);
        fflush(stdout);
    }
    return 0;
}
"#;
    s
}

fn scratch(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bls12_381_emit_host");
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn have(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn run_style(style: PointStyle, fq_mul_rolled: bool) {
    let o = Options {
        point_style: style,
        fq_mul_rolled,
        ..Options::default_for(Dialect::Cuda)
    };
    let tag = format!("{style:?}{}", if fq_mul_rolled { "_rolled" } else { "" }).to_lowercase();
    let src = scratch(&format!("probe_{tag}.cpp"));
    let bin = scratch(&format!("probe_{tag}"));
    std::fs::write(
        &src,
        format!("{SHIM}{}{}", module(Dialect::Cuda, &o), driver()),
    )
    .unwrap();
    let t = std::time::Instant::now();
    let out = Command::new("c++")
        .args(["-std=c++17", "-O1", "-w", "-o"])
        .arg(&bin)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "c++ failed on {}:\n{}",
        src.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    println!("{tag}: compiled in {:.1} s", t.elapsed().as_secs_f64());

    let mut child = Command::new(&bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut checked = 0;
    for (k, p) in PROBES.iter().enumerate() {
        for c in cases(p, 512, 0xC0DA + k as u64) {
            let h = [
                k as u32,
                c.n as u32,
                c.z,
                c.a.len() as u32,
                c.b.len() as u32,
                c.want.len() as u32,
            ];
            let mut req = Vec::new();
            for w in h.iter().chain(&c.a).chain(&c.b) {
                req.extend_from_slice(&w.to_le_bytes());
            }
            stdin.write_all(&req).unwrap();
            stdin.flush().unwrap();
            let mut buf = vec![0u8; 4 * c.want.len()];
            stdout.read_exact(&mut buf).unwrap();
            let got: Vec<u32> = buf
                .chunks(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let ow = p.out.words();
            for i in 0..c.n {
                assert_eq!(
                    got[i * ow..(i + 1) * ow],
                    c.want[i * ow..(i + 1) * ow],
                    "{tag} {} kind {} element {i}",
                    p.name,
                    c.z
                );
            }
            checked += c.n;
        }
    }
    drop(stdin);
    assert!(child.wait().unwrap().success());
    println!("{tag}: {checked} probe elements bit-equal to the CPU");
}

#[test]
fn cuda_text_matches_the_cpu_on_the_host() {
    if !have("c++") {
        println!("skipped: no c++ on PATH");
        return;
    }
    run_style(PointStyle::Straight, false);
    run_style(PointStyle::Microcoded, true);
}

/// A real CUDA front end over the same text, to PTX for sm_75 (T4), through an LLVM with the
/// NVPTX target. No CUDA SDK is needed: the qualifiers and builtins the text uses are
/// declared by hand below. Set `G16_CUDA_CLANG` to that clang; it defaults to Homebrew's.
/// Skipped when absent. The microcoded text compiles in about 4 s; the straight text, CUDA's
/// default, is 25 MiB of PTX and 75 s at -O3 on the M2 Max, so it only runs with
/// `G16_CUDA_PTX_STRAIGHT=1`.
#[test]
fn cuda_text_compiles_to_ptx() {
    let clang = std::env::var("G16_CUDA_CLANG")
        .unwrap_or_else(|_| "/opt/homebrew/opt/llvm/bin/clang".into());
    if !Path::new(&clang).exists() {
        println!("skipped: no NVPTX clang at {clang}");
        return;
    }
    let shim = r#"
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
struct uint4 { unsigned int x, y, z, w; };
#define blockIdx_x __nvvm_read_ptx_sreg_ctaid_x()
#define blockDim_x __nvvm_read_ptx_sreg_ntid_x()
#define threadIdx_x __nvvm_read_ptx_sreg_tid_x()
"#;
    let mut styles = vec![PointStyle::Microcoded];
    if std::env::var_os("G16_CUDA_PTX_STRAIGHT").is_some() {
        styles.push(PointStyle::Straight);
    }
    for style in styles {
        let o = Options {
            point_style: style,
            ..Options::default_for(Dialect::Cuda)
        };
        let tag = format!("{style:?}").to_lowercase();
        let text = module(Dialect::Cuda, &o)
            .replace("blockIdx.x", "blockIdx_x")
            .replace("blockDim.x", "blockDim_x")
            .replace("threadIdx.x", "threadIdx_x");
        let src = scratch(&format!("probe_{tag}.cu"));
        let ptx = scratch(&format!("probe_{tag}.ptx"));
        std::fs::write(&src, format!("{shim}{text}")).unwrap();
        let t = std::time::Instant::now();
        let out = Command::new(&clang)
            .args([
                "-x",
                "cuda",
                "--cuda-device-only",
                "--cuda-gpu-arch=sm_75",
                "-nocudainc",
                "-nocudalib",
                "-O3",
                "-S",
                "-o",
            ])
            .arg(&ptx)
            .arg(&src)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "clang cuda failed on {}:\n{}",
            src.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        let p = std::fs::read_to_string(&ptx).unwrap();
        for e in PROBES {
            assert!(
                p.contains(&format!(".entry {}(", e.name)),
                "{tag}: {} missing",
                e.name
            );
        }
        // The 64-bit accumulator form should become the native widening multiply.
        let wide = p.matches("mul.wide.u32").count() + p.matches("mad.wide.u32").count();
        println!(
            "{tag}: PTX {} KiB in {:.1} s, {wide} widening multiplies",
            p.len() / 1024,
            t.elapsed().as_secs_f64()
        );
        assert!(wide > 0);
    }
}
