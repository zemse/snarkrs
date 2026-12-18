//! This Mac's GPU on the BLS12-381 code `BlsMetalBackend` compiles, not a proving benchmark:
//! what the floors of its segments are computed from. Every rate is from the command
//! buffer's own `GPUStartTime` and `GPUEndTime`; the host's commit-and-wait time is printed
//! beside it.
//!
//! - `chain`: dependent chains of the emitted field and point code
//!   (`snarkrs_gpu_layout::bls12_381::emit`, with `G16_BLS_POINT_STYLE` and friends applied
//!   as the backend applies them), one chain a thread from 256 seeds: Fq mul, sqr and add,
//!   Fr mul, Fq2 mul and sqr, G1 and G2 XYZZ madd, add and dbl, at 2^14 to 2^20 threads with
//!   the operation count held, and at 2^5 (one SIMD group) and 2^10 for the latency of a
//!   step. The mul and madd kernels are `probe::BENCHES`; the others are the same entry
//!   points with the step swapped.
//! - `mem`: 32-byte elements copied (one load, one add, one store a word) and read (summed
//!   to one word a thread) at 2^17 to 2^24 elements, and 96-byte rows (a G1 affine base)
//!   gathered at hashed indices from tables of 2^18 to 2^22 rows.
//! - `launch`: an empty command buffer's commit and wait, one no-op dispatch, and the slope
//!   per dispatch, per encoder and per command buffer over 1 to 1024 of each; then a no-op
//!   dispatch by width, the cost of starting a thread.
//!
//! `cargo run --release -p snarkrs-metal --example bls_metal_intrinsics -- [chain|mem|launch]...`
//! (default all). `REPS` (default 7) runs of each after one warm-up; prints the median and
//! the best.

#[cfg(target_os = "macos")]
mod probe {
    use std::ptr::NonNull;
    use std::time::Instant;

    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLResourceOptions,
    };
    use snarkrs_gpu_layout::bls12_381::emit::probe::{cases, module, Ty, BENCHES, PROBES};
    use snarkrs_gpu_layout::bls12_381::emit::{Dialect, Options};
    use snarkrs_metal::mtl::{self, Buffer, CommandBuffer, ComputePipelineState, Device};

    /// The probe ABI (`A`, `B`, `O`, `P`) on kernels that move memory or do nothing.
    const LANES: &str = r#"
#define LANE_ARGS device const uint* A [[buffer(0)]], device const uint* B [[buffer(1)]], \
                  device uint* O [[buffer(2)]], constant uint4& P [[buffer(3)]], \
                  uint gid [[thread_position_in_grid]]

kernel void lane_nop(LANE_ARGS) {
    if (gid >= P.x) { return; }
    O[gid] = gid;
}

// One 32-byte element: eight loads, eight adds, eight stores.
kernel void lane_copy(LANE_ARGS) {
    if (gid >= P.x) { return; }
    uint at = gid * 8u;
    for (uint k = 0u; k < 8u; k++) { O[at + k] = A[at + k] + 1u; }
}

// One 32-byte element read, one word stored.
kernel void lane_read(LANE_ARGS) {
    if (gid >= P.x) { return; }
    uint at = gid * 8u;
    uint s = 0u;
    for (uint k = 0u; k < 8u; k++) { s += A[at + k]; }
    O[gid] = s;
}

// One 96-byte row at a hashed index below P.y read, one word stored.
kernel void lane_gather(LANE_ARGS) {
    if (gid >= P.x) { return; }
    uint h = gid * 2654435761u;
    h ^= h >> 15u;
    h *= 2246822519u;
    h ^= h >> 13u;
    uint at = (h % P.y) * 24u;
    uint s = 0u;
    for (uint k = 0u; k < 24u; k++) { s += A[at + k]; }
    O[gid] = s;
}
"#;

    fn env(k: &str, d: usize) -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// `(median, min)` of `v`.
    fn mm(mut v: Vec<f64>) -> (f64, f64) {
        (median(&mut v), v[0])
    }

    struct Gpu {
        device: Device,
        queue: mtl::CommandQueue,
        library: mtl::Library,
    }

    impl Gpu {
        fn pipeline(&self, name: &str) -> ComputePipelineState {
            let f = mtl::function(&self.library, name).unwrap_or_else(|e| panic!("{name}: {e}"));
            mtl::pipeline(&self.device, &f).unwrap_or_else(|e| panic!("pipeline {name}: {e}"))
        }

        fn words(&self, w: &[u32]) -> Buffer {
            // SAFETY: `w` is readable for its byte length.
            unsafe {
                mtl::buffer_with_data(
                    &self.device,
                    NonNull::from(w).cast(),
                    std::mem::size_of_val(w),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .expect("buffer")
        }

        /// `n` words of shared storage, every page written once so none faults in a run.
        fn scratch(&self, n: usize) -> Buffer {
            let b = mtl::buffer(&self.device, n * 4, MTLResourceOptions::StorageModeShared)
                .expect("buffer");
            // SAFETY: `n` u32s of shared storage no command buffer holds yet.
            let s =
                unsafe { core::slice::from_raw_parts_mut(b.contents().as_ptr() as *mut u32, n) };
            for (i, x) in s.iter_mut().enumerate() {
                *x = i as u32;
            }
            b
        }

        fn cb(&self) -> CommandBuffer {
            self.queue.commandBuffer().expect("command buffer")
        }
    }

    /// Commits `cb` and waits: `(host seconds, GPU seconds)`, or the driver's error. macOS
    /// kills a buffer now and then while something else wants the GPU.
    fn try_run(cb: &CommandBuffer) -> Result<(f64, f64), String> {
        let t = Instant::now();
        cb.commit();
        cb.waitUntilCompleted();
        let wall = t.elapsed().as_secs_f64();
        if cb.status() != MTLCommandBufferStatus::Completed {
            return Err(format!(
                "command buffer {}: {:?}",
                mtl::status_name(cb.status()),
                cb.error()
            ));
        }
        Ok((wall, cb.GPUEndTime() - cb.GPUStartTime()))
    }

    fn run(cb: &CommandBuffer) -> (f64, f64) {
        try_run(cb).unwrap_or_else(|e| panic!("{e}"))
    }

    /// One dispatch of `threads` on the probe ABI in `enc`.
    fn dispatch(
        enc: &mtl::ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        bufs: [&Buffer; 4],
        threads: usize,
    ) {
        enc.setComputePipelineState(pso);
        for (i, b) in bufs.into_iter().enumerate() {
            mtl::set_buffer(enc, i, b, 0);
        }
        let tg = pso.maxTotalThreadsPerThreadgroup().min(256).min(threads);
        enc.dispatchThreads_threadsPerThreadgroup(mtl::size(threads), mtl::size(tg));
    }

    /// One command buffer of one dispatch, `reps()` times after a warm-up: the host and the
    /// GPU seconds of each.
    fn timed(
        gpu: &Gpu,
        pso: &ComputePipelineState,
        bufs: [&Buffer; 4],
        threads: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let (mut wall, mut dev) = (Vec::new(), Vec::new());
        let mut failed = 0;
        let mut r = 0;
        while r <= env("REPS", 7) {
            let cb = gpu.cb();
            let enc = mtl::encoder(&cb);
            dispatch(&enc, pso, bufs, threads);
            enc.endEncoding();
            match try_run(&cb) {
                Ok((w, g)) => {
                    if r > 0 {
                        wall.push(w);
                        dev.push(g);
                    }
                    r += 1;
                }
                // Run again: a killed buffer is no measurement.
                Err(e) => {
                    failed += 1;
                    eprintln!("  run again ({failed}): {e}");
                    assert!(failed < 8, "eight failed command buffers");
                }
            }
        }
        (wall, dev)
    }

    /// 256 seeds of type `t` from the oracle's random cases: canonical values, points on
    /// the curve.
    fn seeds(t: Ty) -> Vec<u32> {
        let p = PROBES
            .iter()
            .find(|p| p.a == t || p.b == t)
            .unwrap_or_else(|| panic!("no probe over {t:?}"));
        let c = &cases(p, 300, 0xBE7C)[0];
        let w = if p.a == t { &c.a } else { &c.b };
        w[w.len() - 256 * t.words()..].to_vec()
    }

    /// The emitted bench kernel `from` again as `name`, its chain step and, with `first`,
    /// the chain's first value swapped.
    fn derive(
        src: &str,
        from: &str,
        name: &str,
        step: (&str, &str),
        first: Option<&str>,
    ) -> String {
        let at = src
            .find(&format!("kernel void {from}("))
            .unwrap_or_else(|| panic!("no kernel {from}"));
        let end = at + src[at..].find("\n}\n").expect("a closing brace") + 3;
        let mut k = src[at..end].replacen(from, name, 1);
        assert!(k.contains(step.0), "{from} has no step {}", step.0);
        k = k.replace(step.0, step.1);
        if let Some(first) = first {
            assert!(k.contains(" x = x0;"), "{from} does not start at x0");
            k = k.replace(" x = x0;", &format!(" x = {first};"));
        }
        k
    }

    fn chain(gpu: &Gpu) {
        // (kernel, chain type, the other operand's type, steps a thread at 2^18 threads)
        let mut rows: Vec<(&str, Ty, Ty, u32)> = Vec::new();
        for b in BENCHES {
            let iters = match b.a {
                Ty::Fq | Ty::Fr => 256,
                Ty::Fq2 => 64,
                _ => 16,
            };
            rows.push((b.name, b.a, b.b, iters));
        }
        rows.extend([
            ("lane_fq_sqr", Ty::Fq, Ty::Fq, 256),
            ("lane_fq_add", Ty::Fq, Ty::Fq, 1024),
            ("lane_fq2_sqr", Ty::Fq2, Ty::Fq2, 64),
            ("lane_g1_add", Ty::G1Xyzz, Ty::G1Aff, 16),
            ("lane_g1_dbl", Ty::G1Xyzz, Ty::G1Aff, 16),
            ("lane_g2_add", Ty::G2Xyzz, Ty::G2Aff, 16),
            ("lane_g2_dbl", Ty::G2Xyzz, Ty::G2Aff, 16),
        ]);
        rows.sort_by_key(|r| {
            [Ty::Fq, Ty::Fr, Ty::Fq2, Ty::G1Xyzz, Ty::G2Xyzz]
                .iter()
                .position(|t| *t == r.1)
        });
        println!("dependent chains, one a thread; M op/s from GPU time, median (best), then from the host's wait");
        for (name, a, b, base) in rows {
            let (sa, sb) = (gpu.words(&seeds(a)), gpu.words(&seeds(b)));
            let pso = gpu.pipeline(name);
            let mut line = format!(
                "  {:<12}",
                name.trim_start_matches("bls_bench_")
                    .trim_start_matches("lane_")
            );
            for log in [5u32, 10, 14, 16, 18, 20] {
                let threads = 1usize << log;
                // The operation count held from 2^14 up; below, a chain no longer than
                // 2^14's, which at one SIMD group is the kernel's latency.
                let iters = if log <= 18 {
                    base << (18 - log.max(14))
                } else {
                    base >> (log - 18)
                };
                let out = gpu.scratch(threads * a.words());
                let p = gpu.words(&[threads as u32, iters, 0, 0]);
                let (wall, dev) = timed(gpu, &pso, [&sa, &sb, &out, &p], threads);
                let ops = threads as f64 * f64::from(iters) / 1e6;
                let (gm, gb) = mm(dev);
                let (wm, _) = mm(wall);
                line.push_str(&format!(
                    " | 2^{log} x {iters:<5} {:8.1} ({:8.1}) host {:8.1}",
                    ops / gm,
                    ops / gb,
                    ops / wm
                ));
                if log == 5 {
                    line.push_str(&format!(", {:.0} ns a step", gm * 1e9 / f64::from(iters)));
                }
            }
            println!("{line}");
        }
    }

    fn mem(gpu: &Gpu) {
        let copy = gpu.pipeline("lane_copy");
        let read = gpu.pipeline("lane_read");
        let gather = gpu.pipeline("lane_gather");
        let dummy = gpu.words(&[0u32; 4]);
        println!("memory, GB/s from GPU time, median (best); host in brackets");
        for log in [17u32, 18, 20, 22, 24] {
            let n = 1usize << log;
            let (src, dst) = (gpu.scratch(n * 8), gpu.scratch(n * 8));
            let p = gpu.words(&[n as u32, 0, 0, 0]);
            let gb = (n * 32) as f64 / 1e9;
            let (cw, cd) = timed(gpu, &copy, [&src, &dummy, &dst, &p], n);
            let (rw, rd) = timed(gpu, &read, [&src, &dummy, &dst, &p], n);
            let ((cm, cb), (cwm, _)) = (mm(cd), mm(cw));
            let ((rm, rb), (rwm, _)) = (mm(rd), mm(rw));
            println!(
                "  2^{log} x 32 B ({:4} MiB): copy {:6.1} ({:6.1}) GB/s read and as much written [{:6.1}] | read {:6.1} ({:6.1}) GB/s [{:6.1}]",
                (n * 32) >> 20,
                gb / cm,
                gb / cb,
                gb / cwm,
                gb / rm,
                gb / rb,
                gb / rwm
            );
        }
        let threads = 1usize << 20;
        let out = gpu.scratch(threads);
        for log in [16u32, 18, 20, 22] {
            let rows = 1usize << log;
            let table = gpu.scratch(rows * 24);
            let p = gpu.words(&[threads as u32, rows as u32, 0, 0]);
            let (w, d) = timed(gpu, &gather, [&table, &dummy, &out, &p], threads);
            let ((m, b), (wm, _)) = (mm(d), mm(w));
            let gb = (threads * 96) as f64 / 1e9;
            println!(
                "  2^20 random 96 B rows of 2^{log} ({:4} MiB): {:6.1} ({:6.1}) GB/s, {:5.2} ns a row [{:6.1}]",
                (rows * 96) >> 20,
                gb / m,
                gb / b,
                m * 1e9 / threads as f64,
                gb / wm
            );
        }
    }

    fn launch(gpu: &Gpu) {
        let nop = gpu.pipeline("lane_nop");
        let dummy = gpu.words(&[0u32; 4]);
        let out = gpu.scratch(1 << 22);
        let one = gpu.words(&[1u32, 0, 0, 0]);
        let reps = 30 * env("REPS", 7);
        let us = |v: Vec<f64>| {
            let (m, b) = mm(v);
            (m * 1e6, b * 1e6)
        };
        // An empty command buffer.
        let mut wall = Vec::new();
        for _ in 0..reps {
            wall.push(run(&gpu.cb()).0);
        }
        let (m, b) = us(wall);
        println!("launch, us, median (best) of {reps}");
        println!("  empty command buffer, commit and wait: host {m:7.1} ({b:7.1})");

        // `cbs` command buffers of `encs` encoders of `disp` one-thread dispatches,
        // committed back to back and waited on in order: the host's encoding, the rest of
        // its time to the last completion, and the buffers' GPU time summed.
        let shape = |cbs: usize, encs: usize, disp: usize| {
            let (mut enc_t, mut wall, mut dev) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..reps.div_ceil(cbs * encs * disp).max(5) {
                let start = Instant::now();
                let mut encode = 0.0;
                let bufs: Vec<CommandBuffer> = (0..cbs)
                    .map(|_| {
                        let t = Instant::now();
                        let cb = gpu.cb();
                        for _ in 0..encs {
                            let enc = mtl::encoder(&cb);
                            for _ in 0..disp {
                                dispatch(&enc, &nop, [&dummy, &dummy, &out, &one], 1);
                            }
                            enc.endEncoding();
                        }
                        encode += t.elapsed().as_secs_f64();
                        cb.commit();
                        cb
                    })
                    .collect();
                for cb in &bufs {
                    cb.waitUntilCompleted();
                    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                }
                enc_t.push(encode);
                wall.push(start.elapsed().as_secs_f64() - encode);
                dev.push(
                    bufs.iter()
                        .map(|cb| cb.GPUEndTime() - cb.GPUStartTime())
                        .sum(),
                );
            }
            (us(enc_t).0, us(wall).0, us(dev).0)
        };
        let base = shape(1, 1, 1);
        println!(
            "  1 buffer, 1 encoder, 1 one-thread dispatch: encode {:.1}, commit and wait {:.1}, GPU {:.1}",
            base.0, base.1, base.2
        );
        // A queue hands out 64 command buffers at most until one is released, so their
        // slope is taken below that.
        let wide = [16usize, 256, 1024];
        type Shape<'a> = &'a dyn Fn(usize) -> (f64, f64, f64);
        let kinds: [(&str, &[usize], Shape<'_>); 3] = [
            ("dispatch (one encoder)", &wide, &|k| shape(1, 1, k)),
            ("encoder (one buffer)", &wide, &|k| shape(1, k, 1)),
            ("command buffer", &[16, 48], &|k| shape(k, 1, 1)),
        ];
        for (what, ks, f) in kinds {
            for &k in ks {
                let t = f(k);
                let d = (k - 1) as f64;
                println!(
                    "  per {what}, from {k:4}: encode {:6.2}, commit and wait {:6.2}, GPU {:6.2}",
                    (t.0 - base.0) / d,
                    (t.1 - base.1) / d,
                    (t.2 - base.2) / d
                );
            }
        }
        // A no-op by width: starting threads.
        for log in [10u32, 14, 18, 20, 22] {
            let threads = 1usize << log;
            let p = gpu.words(&[threads as u32, 0, 0, 0]);
            let (w, d) = timed(gpu, &nop, [&dummy, &dummy, &out, &p], threads);
            let ((m, b), (wm, _)) = (mm(d), mm(w));
            println!(
                "  no-op dispatch of 2^{log} threads: GPU {:8.1} ({:8.1}) us, {:6.3} ns a thread; host {:8.1} us",
                m * 1e6,
                b * 1e6,
                m * 1e9 / threads as f64,
                wm * 1e6
            );
        }
    }

    pub fn main() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let want = |s: &str| args.is_empty() || args.iter().any(|a| a == s);
        let o = Options::from_env(Dialect::Msl);
        let mut src = module(Dialect::Msl, &o);
        let extra = [
            derive(
                &src,
                "bls_bench_fq_mul",
                "lane_fq_sqr",
                ("bls_fq_mul(x, y)", "bls_fq_sqr(x)"),
                None,
            ),
            derive(
                &src,
                "bls_bench_fq_mul",
                "lane_fq_add",
                ("bls_fq_mul(x, y)", "bls_fq_add(x, y)"),
                None,
            ),
            derive(
                &src,
                "bls_bench_fq2_mul",
                "lane_fq2_sqr",
                ("bls_fq2_mul(x, y)", "bls_fq2_sqr(x)"),
                None,
            ),
            // A full addition of the seed to a chain that starts one mixed addition off it,
            // so no step adds a point to itself.
            derive(
                &src,
                "bls_bench_g1_madd",
                "lane_g1_add",
                ("x = bls_g1_madd(x, y);", "x = bls_g1_add(x, x0);"),
                Some("bls_g1_madd(x0, y)"),
            ),
            derive(
                &src,
                "bls_bench_g1_madd",
                "lane_g1_dbl",
                ("bls_g1_madd(x, y)", "bls_g1_dbl(x)"),
                None,
            ),
            derive(
                &src,
                "bls_bench_g2_madd",
                "lane_g2_add",
                ("x = bls_g2_madd(x, y);", "x = bls_g2_add(x, x0);"),
                Some("bls_g2_madd(x0, y)"),
            ),
            derive(
                &src,
                "bls_bench_g2_madd",
                "lane_g2_dbl",
                ("bls_g2_madd(x, y)", "bls_g2_dbl(x)"),
                None,
            ),
        ];
        for k in extra {
            src.push('\n');
            src.push_str(&k);
        }
        src.push_str(LANES);
        let device = mtl::system_default().expect("no Metal device");
        let t = Instant::now();
        let library =
            mtl::library(&device, &src).unwrap_or_else(|e| panic!("MSL compile failed:\n{e}"));
        println!(
            "{}, {}; MSL {:.0} KiB compiled in {:.2} s",
            device.name(),
            o.tag(),
            src.len() as f64 / 1024.0,
            t.elapsed().as_secs_f64()
        );
        let gpu = Gpu {
            queue: mtl::command_queue(&device).expect("command queue"),
            library,
            device,
        };
        if want("chain") {
            chain(&gpu);
        }
        if want("mem") {
            mem(&gpu);
        }
        if want("launch") {
            launch(&gpu);
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    probe::main();
    #[cfg(not(target_os = "macos"))]
    panic!("the Metal backends are only built on macOS");
}
