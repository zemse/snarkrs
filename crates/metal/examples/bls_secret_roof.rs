//! The secret key scale's kernel (`shaders/bls12_381/ceremony_secret.metal`) against this
//! Mac's GPU: the kernel as shipped, cut by digits, beside chains of what it is made of,
//! so a contribution's device time has a roof to be held to. Every time is a command
//! buffer's own `GPUEndTime - GPUStartTime`.
//!
//! - `counts`: no device. The Fq products and the Fq additions and subtractions of each
//!   emitted function the kernel calls, counted in the source the library compiles, and
//!   of one product of each group by the kernel's own loop bounds.
//! - `field`: dependent chains a thread of `bls_fq_mul`, a square through it, `bls_fq_add`,
//!   `bls_fq2_mul` and `bls_fq2_sqr`, and the complete doubling and addition of each group:
//!   us a step of one thread, and M steps/s over the dispatch.
//! - `scan`: the masked scan of the eight-entry table as the kernel reads it, and a read
//!   at the index, which no secret kernel may do, to price the scan.
//! - `ladder`: the shipped `bsec_mul` whole, its table alone, and its digits one span at a
//!   time (`from` and `until` as the host cuts them), so a digit's cost is a slope; then
//!   the same kernel with the scan replaced by the indexed read.
//! - `cut` (only when named): the ladder in `CUTS` (default `1,2,3,4,5,6,8`) command
//!   buffers of one dispatch each, `ONLY` one group (`g1` or `g2`): the kernel as shipped,
//!   which keeps its table in device memory, beside one that builds it in every dispatch
//!   and one that scans it where it lies, each held to the shipped kernel's bytes.
//! - `pressure`: the Fq product chain again in a thread that holds the kernel's table.
//! - `jacobian`: chains of the field operations of the incomplete Jacobian doubling and
//!   mixed addition (2M + 5S and 7M + 4S), which no kernel uses, beside the complete ones:
//!   what lighter formulas would run at.
//!
//! `cargo run --release -p snarkrs-metal --example bls_secret_roof -- [counts|field|scan|ladder|pressure|jacobian]...`
//! (default all). `THREADS` (default `32,2048,8192,16384,65536`) the widths of a dispatch,
//! `GROUP` (default 64, the engine's) the threads of a threadgroup, `REPS` (default 7) runs
//! of each after a warm-up; prints the median and the best. A chain is shortened in
//! proportion past 8,192 threads, so a dispatch stays about as long as the engine's; one
//! the system still kills three times prints `nan`.
//!
//! Timing only: the inputs are points of the curve and reduced residues, the constants
//! of the endomorphisms are residues and not the curve's, and no output is read. The
//! kernel does the same work whatever its operands, which is its point.

#[cfg(target_os = "macos")]
mod probe {
    use std::ptr::NonNull;

    use objc2_metal::MTLBuffer;
    use objc2_metal::{
        MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLResourceOptions,
    };
    use snarkrs_gpu_layout::bls12_381::emit::probe::{cases, Ty, PROBES};
    use snarkrs_gpu_layout::bls12_381::emit::{self, complete, Dialect, Group, Options};
    use snarkrs_metal::bls12_381::ceremony::secret::SECRET_MSL;
    use snarkrs_metal::mtl::{self, Buffer, ComputePipelineState, Device};

    /// Chains and cut-down ladders over the shipped kernel's own functions.
    const ROOF: &str = r#"
inline BlsFq roof_mul(BlsFq a, BlsFq b) { return bls_fq_mul(a, b); }
inline BlsFq2 roof_mul(BlsFq2 a, BlsFq2 b) { return bls_fq2_mul(a, b); }
inline BlsFq roof_sqr(BlsFq a) { return bls_fq_mul(a, a); }
inline BlsFq2 roof_sqr(BlsFq2 a) { return bls_fq2_sqr(a); }
inline BlsFq roof_sum(BlsFq a, BlsFq b) { return bls_fq_add(a, b); }
inline BlsFq2 roof_sum(BlsFq2 a, BlsFq2 b) { return bls_fq2_add(a, b); }
inline BlsFq roof_xor(BlsFq a, BlsFq b)
{
    for (uint i = 0u; i < 12u; i++) { a.v[i] ^= b.v[i]; }
    return a;
}
inline BlsFq2 roof_xor(BlsFq2 a, BlsFq2 b)
{
    a.c0 = roof_xor(a.c0, b.c0);
    a.c1 = roof_xor(a.c1, b.c1);
    return a;
}

inline uint roof_word(BlsFq a) { return a.v[0]; }
inline uint roof_word(BlsFq2 a) { return a.c0.v[0]; }

// kind 0: x = x y; 1: x = x^2; 2: x = x + y; 3: P = 2P; 4: P = P + Q. `from` steps.
template <typename A, typename P>
inline void roof_chain(device const A* pts, device P* out, constant BlsSecParams& p,
                       uint kind, uint gid)
{
    if (gid >= p.n) { return; }
    P r = bsec_load(pts[gid]);
    P q = bsec_add(r, r);
    for (int i = 0; i < p.from; i++) {
        if (kind == 0u) { r.x = roof_mul(r.x, r.y); }
        if (kind == 1u) { r.x = roof_sqr(r.x); }
        if (kind == 2u) { r.x = roof_sum(r.x, r.y); }
        if (kind == 3u) { r = bsec_dbl(r); }
        if (kind == 4u) { r = bsec_add(r, q); }
    }
    out[gid] = r;
}

// The kernel's table, then `from` reads of it folded into one point by exclusive or:
// under masks as the kernel reads (direct 0), or at the index (direct 1).
template <typename A, typename P>
inline void roof_scan(device const A* pts, device const uint* scalars, device P* out,
                      constant BlsSecParams& p, uint direct, uint gid)
{
    if (gid >= p.n) { return; }
    P base = bsec_load(pts[gid]);
    P tab[BLS_SEC_TABLE];
    P two = base;
    for (uint j = 0u; j < BLS_SEC_TABLE; j++) {
        P a = base;
        P b = base;
        if (j != 0u) {
            a = tab[j - 1u];
            b = two;
        }
        P r = bsec_add(a, b);
        if (j == 0u) {
            two = r;
            tab[0] = base;
        } else {
            tab[j] = r;
        }
    }
    uint k0 = scalars[8u * gid];
    uint k1 = scalars[8u * gid + 1u];
    P acc = two;
    for (int i = 0; i < p.from; i++) {
        uint idx = ((k0 >> (uint(i) % 29u)) ^ (k1 >> (uint(i) % 23u)) ^ roof_word(acc.x)) & 7u;
        P q = tab[0];
        if (direct != 0u) {
            q = tab[idx];
        } else {
            for (uint e = 1u; e < BLS_SEC_TABLE; e++) {
                q = bsec_psel(bsec_eq(idx, e), tab[e], q);
            }
        }
        acc.x = roof_xor(acc.x, q.x);
        acc.y = roof_xor(acc.y, q.y);
        acc.z = roof_xor(acc.z, q.z);
    }
    out[gid] = acc;
}

// The Fq product chain of kind 0 in a thread that holds the table: `from` products of
// the accumulator's x by an entry's y, the entry changed every sixteenth by its index.
template <typename A, typename P>
inline void roof_held(device const A* pts, device P* out, constant BlsSecParams& p, uint gid)
{
    if (gid >= p.n) { return; }
    P base = bsec_load(pts[gid]);
    P tab[BLS_SEC_TABLE];
    P two = bsec_add(base, base);
    tab[0] = base;
    for (uint j = 1u; j < BLS_SEC_TABLE; j++) {
        tab[j] = bsec_add(tab[j - 1u], two);
    }
    P acc = two;
    for (int i = 0; i < p.from; i++) {
        acc.x = roof_mul(acc.x, tab[(uint(i) >> 4u) & 7u].y);
    }
    out[gid] = acc;
}

inline BlsFq roof_dif(BlsFq a, BlsFq b) { return bls_fq_sub(a, b); }
inline BlsFq2 roof_dif(BlsFq2 a, BlsFq2 b) { return bls_fq2_sub(a, b); }

// What the incomplete Jacobian formulas would cost here, as chains of their field
// operations in their order (EFD dbl-2009-l, 2M + 5S, and madd-2007-bl, 7M + 4S, both for
// a = 0). No kernel uses them: they have cases the complete formulas do not.
template <typename P>
inline P roof_jdbl(P p)
{
    auto a = roof_sqr(p.x);
    auto b = roof_sqr(p.y);
    auto c = roof_sqr(b);
    auto t = roof_sum(p.x, b);
    auto d = roof_dif(roof_dif(roof_sqr(t), a), c);
    d = roof_sum(d, d);
    auto e = roof_sum(roof_sum(a, a), a);
    auto f = roof_sqr(e);
    P r;
    r.x = roof_dif(f, roof_sum(d, d));
    auto c2 = roof_sum(c, c);
    auto c4 = roof_sum(c2, c2);
    r.y = roof_dif(roof_mul(e, roof_dif(d, r.x)), roof_sum(c4, c4));
    auto yz = roof_mul(p.y, p.z);
    r.z = roof_sum(yz, yz);
    return r;
}

// `q` affine in its x and y.
template <typename P>
inline P roof_jmadd(P p, P q)
{
    auto zz = roof_sqr(p.z);
    auto u2 = roof_mul(q.x, zz);
    auto s2 = roof_mul(roof_mul(q.y, p.z), zz);
    auto h = roof_dif(u2, p.x);
    auto hh = roof_sqr(h);
    auto i = roof_sum(hh, hh);
    i = roof_sum(i, i);
    auto j = roof_mul(h, i);
    auto w = roof_dif(s2, p.y);
    w = roof_sum(w, w);
    auto v = roof_mul(p.x, i);
    P r;
    r.x = roof_dif(roof_dif(roof_sqr(w), j), roof_sum(v, v));
    auto yj = roof_mul(p.y, j);
    r.y = roof_dif(roof_mul(w, roof_dif(v, r.x)), roof_sum(yj, yj));
    r.z = roof_dif(roof_dif(roof_sqr(roof_sum(p.z, h)), zz), hh);
    return r;
}

template <typename A, typename P>
inline void roof_jac(device const A* pts, device P* out, constant BlsSecParams& p,
                     uint kind, uint gid)
{
    if (gid >= p.n) { return; }
    P r = bsec_load(pts[gid]);
    P q = bsec_load(pts[(gid + 1u) % p.n]);
    for (int i = 0; i < p.from; i++) {
        if (kind == 0u) { r = roof_jdbl(r); }
        if (kind == 1u) { r = roof_jmadd(r, q); }
    }
    out[gid] = r;
}

#define ROOF_ARGS(A, P) device const A* pts [[buffer(0)]], device const uint* scalars [[buffer(1)]], \
    device P* out [[buffer(2)]], constant BlsSecParams& p [[buffer(3)]], \
    constant BlsSecConsts& cc [[buffer(4)]], device P* tabs [[buffer(5)]], \
    uint gid [[thread_position_in_grid]]

#define ROOF_GROUP(g, A, P) \
kernel void roof_mul_##g(ROOF_ARGS(A, P)) { roof_chain(pts, out, p, 0u, gid); } \
kernel void roof_sqr_##g(ROOF_ARGS(A, P)) { roof_chain(pts, out, p, 1u, gid); } \
kernel void roof_sum_##g(ROOF_ARGS(A, P)) { roof_chain(pts, out, p, 2u, gid); } \
kernel void roof_dbl_##g(ROOF_ARGS(A, P)) { roof_chain(pts, out, p, 3u, gid); } \
kernel void roof_add_##g(ROOF_ARGS(A, P)) { roof_chain(pts, out, p, 4u, gid); } \
kernel void roof_jdbl_##g(ROOF_ARGS(A, P)) { roof_jac(pts, out, p, 0u, gid); } \
kernel void roof_jmadd_##g(ROOF_ARGS(A, P)) { roof_jac(pts, out, p, 1u, gid); } \
kernel void roof_scan_##g(ROOF_ARGS(A, P)) { roof_scan(pts, scalars, out, p, 0u, gid); } \
kernel void roof_read_##g(ROOF_ARGS(A, P)) { roof_scan(pts, scalars, out, p, 1u, gid); } \
kernel void roof_held_##g(ROOF_ARGS(A, P)) { roof_held(pts, out, p, gid); } \
kernel void roof_ladder_##g(ROOF_ARGS(A, P)) { bsec_mul(pts, scalars, out, tabs, p, cc, gid); } \
kernel void roof_indexed_##g(ROOF_ARGS(A, P)) { bsec_mul_indexed(pts, scalars, out, tabs, p, cc, gid); } \
kernel void roof_rebuilt_##g(ROOF_ARGS(A, P)) { bsec_mul_rebuilt(pts, scalars, out, tabs, p, cc, gid); } \
kernel void roof_far_##g(ROOF_ARGS(A, P)) { bsec_mul_far(pts, scalars, out, tabs, p, cc, gid); }

ROOF_GROUP(g1, BlsG1Aff, BlsG1Proj)
ROOF_GROUP(g2, BlsG2Aff, BlsG2Proj)
"#;

    fn env(k: &str, d: usize) -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    }

    /// `(median, min)` of `v`.
    fn mm(mut v: Vec<f64>) -> (f64, f64) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[v.len() / 2], v[0])
    }

    /// The shipped library with its two entry points cut off, copies of `bsec_mul` that
    /// read the table at the index, build it in every dispatch and scan it in device
    /// memory, and [`ROOF`].
    fn source(o: &Options) -> String {
        let mut s = emit::field(Dialect::Msl, o);
        for g in [Group::G1, Group::G2] {
            s.push_str(&emit::curve(Dialect::Msl, o, g));
            s.push_str(&complete::emit(Dialect::Msl, g));
        }
        let cut = SECRET_MSL
            .find("kernel void bls_sec_mul_g1(")
            .expect("the G1 entry point");
        let head = &SECRET_MSL[..cut];
        let at = head
            .find("// out[i] = k_i P_i over affine points")
            .expect("bsec_mul");
        let scan = "            P q = tab[0];\n            for (uint e = 1u; e < BLS_SEC_TABLE; e++) {\n                q = bsec_psel(bsec_eq(idx, e), tab[e], q);\n            }\n";
        assert!(head[at..].contains(scan), "bsec_mul's scan has moved");
        let indexed = head[at..]
            .replace("bsec_mul(", "bsec_mul_indexed(")
            .replace(scan, "            P q = tab[idx];\n");
        // The kernel as it was before its table stayed on the device, building it in every
        // dispatch, and one that scans the table where it lies and never loads it.
        let (top, last, load) = (
            "    if (p.from == top) {\n        P base",
            "        if (p.until != -1) {\n",
            "            tab[j] = tabs[BLS_SEC_TABLE * i + j];\n",
        );
        for part in [top, last, load] {
            assert!(head[at..].contains(part), "bsec_mul has moved: {part}");
        }
        let rebuilt = head[at..]
            .replace("bsec_mul(", "bsec_mul_rebuilt(")
            .replace(top, "    if (true) {\n        P base")
            .replace(last, "        if (false) {\n");
        let far = head[at..]
            .replace("bsec_mul(", "bsec_mul_far(")
            .replace(last, "        {\n")
            .replace(load, "")
            .replace(
                scan,
                "            P q = tabs[BLS_SEC_TABLE * i];\n            for (uint e = 1u; e < BLS_SEC_TABLE; e++) {\n                q = bsec_psel(bsec_eq(idx, e), tabs[BLS_SEC_TABLE * i + e], q);\n            }\n",
            );
        format!("{s}\n{head}\n{indexed}\n{rebuilt}\n{far}\n{ROOF}\n#endif\n")
    }

    /// `(Fq products, Fq additions and subtractions)` of the emitted function `name`, through
    /// every `bls_` function it calls; a name the source does not define counts nothing.
    fn ops(src: &str, name: &str) -> (u64, u64) {
        match name {
            "bls_fq_mul" => return (1, 0),
            "bls_fq_add" | "bls_fq_sub" => return (0, 1),
            _ => {}
        }
        let Some(at) = src.find(&format!(" {name}(")) else {
            return (0, 0);
        };
        let Some(open) = src[at..].find('{') else {
            return (0, 0);
        };
        // A declaration, or a call in some other body: not this function's definition.
        if src[at..at + open].contains(';') {
            return (0, 0);
        }
        let end = src[at..].find("\n}\n").expect("a closing brace");
        let body = &src[at + open..at + end];
        let mut sum = (0, 0);
        let mut rest = body;
        while let Some(i) = rest.find("bls_") {
            let tail = &rest[i..];
            let len = tail
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(tail.len());
            if tail[len..].starts_with('(') && &tail[..len] != name {
                let (m, a) = ops(src, &tail[..len]);
                sum = (sum.0 + m, sum.1 + a);
            }
            rest = &tail[len..];
        }
        sum
    }

    fn counts(src: &str) {
        println!("counts: Fq products, Fq additions and subtractions");
        let show = |name: &str| {
            let (m, a) = ops(src, name);
            println!("  {name:<20} {m:>4} {a:>4}");
            (m, a)
        };
        show("bls_fq2_mul");
        show("bls_fq2_sqr");
        for (g, dims, digits, endo) in [("g1", 2u64, 33u64, 1u64), ("g2", 4, 17, 14)] {
            let add = show(&format!("bls_{g}_proj_add"));
            let dbl = show(&format!("bls_{g}_proj_dbl"));
            // The table's eight additions, four doublings a digit under the top one, an
            // addition a part a digit less the top digit's copy, and a correction a part.
            let (adds, dbls) = (8 + dims * digits - 1 + dims, 4 * (digits - 1));
            let reads = dims * (digits + 1);
            // The endomorphisms' products over a digit's parts: beta on G1's second, psi's
            // five on G2's odd parts and psi^2's two on its upper two.
            let endos = endo * (digits + 1);
            println!(
                "  a {g} product: {adds} additions, {dbls} doublings, {reads} scans of 8 entries \
                 ({} words read), {endos} products in the endomorphisms: {} Fq products, {} \
                 additions and subtractions before the negations",
                reads * 8 * 3 * 12 * (dims / 2),
                adds * add.0 + dbls * dbl.0 + endos,
                adds * add.1 + dbls * dbl.1,
            );
        }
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
    }

    /// 256 seeds of type `t` from the oracle's random cases, repeated to `n` elements.
    fn seeds(t: Ty, n: usize) -> Vec<u32> {
        let p = PROBES
            .iter()
            .find(|p| p.a == t || p.b == t)
            .unwrap_or_else(|| panic!("no probe over {t:?}"));
        let c = &cases(p, 300, 0xBE7C)[0];
        let w = if p.a == t { &c.a } else { &c.b };
        let w = &w[w.len() - 256 * t.words()..];
        w.iter().copied().cycle().take(n * t.words()).collect()
    }

    /// One group's buffers at one width.
    struct Lane<'a> {
        gpu: &'a Gpu,
        threads: usize,
        pts: Buffer,
        ks: Buffer,
        out: Buffer,
        cc: Buffer,
        /// A thread's table, for the kernels that keep it on the device.
        tabs: Buffer,
        out_bytes: usize,
    }

    impl<'a> Lane<'a> {
        fn new(gpu: &'a Gpu, g2: bool, threads: usize) -> Self {
            let aff = if g2 { Ty::G2Aff } else { Ty::G1Aff };
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            let ks: Vec<u32> = (0..threads * 8)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 32) as u32
                })
                .collect();
            // Five residues where the endomorphisms' constants go.
            let cc: Vec<u32> = seeds(Ty::G1Aff, 3)[..60].to_vec();
            let co = if g2 { 24 } else { 12 };
            Lane {
                gpu,
                threads,
                pts: gpu.words(&seeds(aff, threads)),
                ks: gpu.words(&ks),
                out: gpu.words(&vec![0u32; threads * 3 * co]),
                cc: gpu.words(&cc),
                tabs: gpu.words(&vec![0u32; threads * 24 * co]),
                out_bytes: threads * 12 * co,
            }
        }

        /// One command buffer of one dispatch with `BlsSecParams` `(threads, 0, from,
        /// until)`: GPU seconds, median and best.
        fn time(&self, pso: &ComputePipelineState, from: i32, until: i32) -> (f64, f64) {
            self.time_of(pso, from, until, env("REPS", 7))
        }

        /// [`Self::time`] over `reps` runs after the first; zeros for none.
        fn time_of(
            &self,
            pso: &ComputePipelineState,
            from: i32,
            until: i32,
            reps: usize,
        ) -> (f64, f64) {
            let p = self
                .gpu
                .words(&[self.threads as u32, 0, from as u32, until as u32]);
            let mut dev = Vec::new();
            let (mut r, mut failed) = (0, 0);
            while r <= reps {
                let cb = self.gpu.queue.commandBuffer().expect("command buffer");
                let enc = mtl::encoder(&cb);
                enc.setComputePipelineState(pso);
                for (i, b) in [&self.pts, &self.ks, &self.out, &p, &self.cc, &self.tabs]
                    .into_iter()
                    .enumerate()
                {
                    mtl::set_buffer(&enc, i, b, 0);
                }
                // 64 a threadgroup is what the engine dispatches (`enc::dispatch_1d`).
                let tg = pso
                    .maxTotalThreadsPerThreadgroup()
                    .min(env("GROUP", 64))
                    .min(self.threads);
                enc.dispatchThreads_threadsPerThreadgroup(mtl::size(self.threads), mtl::size(tg));
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                if cb.status() != MTLCommandBufferStatus::Completed {
                    // Run again: a killed buffer is no measurement, and three are none.
                    failed += 1;
                    if failed == 3 {
                        eprintln!("  killed three times: {}", mtl::status_name(cb.status()));
                        return (f64::NAN, f64::NAN);
                    }
                    continue;
                }
                if r > 0 {
                    dev.push(cb.GPUEndTime() - cb.GPUStartTime());
                }
                r += 1;
            }
            if dev.is_empty() {
                return (0.0, 0.0);
            }
            mm(dev)
        }

        /// What the last dispatches left in `out`.
        fn read(&self) -> Vec<u8> {
            // SAFETY: the buffer is `out_bytes` long and no command buffer is running.
            unsafe {
                std::slice::from_raw_parts(
                    self.out.contents().as_ptr() as *const u8,
                    self.out_bytes,
                )
            }
            .to_vec()
        }
    }

    fn widths() -> Vec<usize> {
        match std::env::var("THREADS") {
            Ok(v) => v.split(',').map(|x| x.parse().expect("THREADS")).collect(),
            Err(_) => vec![32, 2048, 8192, 16384, 65536],
        }
    }

    /// A chain kernel at two lengths: the step is their difference, so what a thread does
    /// once (its load, the table, its store) cancels.
    fn step(lane: &Lane, pso: &ComputePipelineState, short: i32, long: i32) -> (f64, f64) {
        let cut = (lane.threads / 8192).max(1) as i32;
        let (short, long) = ((short / cut).max(2), (long / cut).max(8));
        let (s, sb) = lane.time(pso, short, 0);
        let (l, lb) = lane.time(pso, long, 0);
        let n = f64::from(long - short);
        ((l - s) / n, (lb - sb) / n)
    }

    fn chains(gpu: &Gpu, title: &str, rows: &[(&str, bool, i32, i32)]) {
        println!(
            "{title}: us a step of one thread, median (best), and M steps/s over the dispatch"
        );
        for &(name, g2, short, long) in rows {
            let pso = gpu.pipeline(name);
            let mut line = format!("  {:<18}", name.trim_start_matches("roof_"));
            for threads in widths() {
                let lane = Lane::new(gpu, g2, threads);
                let (m, b) = step(&lane, &pso, short, long);
                line.push_str(&format!(
                    " | {threads:>6}: {:8.3} ({:8.3}) {:8.1}",
                    m * 1e6,
                    b * 1e6,
                    threads as f64 / m / 1e6
                ));
            }
            println!("{line}");
        }
    }

    fn ladder(gpu: &Gpu) {
        println!("ladder: GPU ms of one dispatch, median (best); digits `from ..= until`, -1 the corrections");
        for (g, g2, top) in [("g1", false, 32i32), ("g2", true, 16)] {
            for kernel in ["ladder", "indexed"] {
                let pso = gpu.pipeline(&format!("roof_{kernel}_{g}"));
                for threads in widths() {
                    let lane = Lane::new(gpu, g2, threads);
                    let mut line = format!("  {kernel:<8} {g} {threads:>6}:");
                    let half = top / 2;
                    // Whole; the table and the first digit, a copy; then two spans of digits.
                    for (label, from, until) in [
                        ("whole", top, -1),
                        ("table and top digit", top, top),
                        ("upper", top, half + 1),
                        ("lower", half, 0),
                        ("corrections", -1, -1),
                    ] {
                        let (m, b) = lane.time(&pso, from, until);
                        line.push_str(&format!(" {label} {:.2} ({:.2})", m * 1e3, b * 1e3));
                        if label == "whole" {
                            line.push_str(&format!(
                                ", {:.3} us a product",
                                m * 1e6 / threads as f64
                            ));
                        }
                    }
                    println!("{line}");
                }
            }
        }
    }

    /// The digits of each of `cuts` dispatches, as `secret::spans` cuts them.
    fn spans(top: i32, cuts: usize) -> Vec<(i32, i32)> {
        let rounds = top as usize + 2;
        let mut from = top;
        let cuts = cuts.clamp(1, rounds);
        (0..cuts)
            .map(|j| {
                let len = (rounds / cuts + usize::from(j >= cuts - rounds % cuts)) as i32;
                let span = (from, from - len + 1);
                from -= len;
                span
            })
            .collect()
    }

    /// The ladder in `CUTS` command buffers of one dispatch each: the kernel that builds its
    /// table in every one, the shipped one, which keeps it in device memory, and the one
    /// that scans it there. Each kernel's cut ladder is first run once in order and its
    /// results held to the shipped kernel's in one dispatch, byte for byte.
    fn cut(gpu: &Gpu) {
        println!("cut: a ladder in k command buffers; us a product by the sum of their medians (of their bests), and the longest buffer's median, ms");
        let cuts: Vec<usize> = match std::env::var("CUTS") {
            Ok(v) => v.split(',').map(|x| x.parse().expect("CUTS")).collect(),
            Err(_) => vec![1, 2, 3, 4, 5, 6, 8],
        };
        for (g, g2, top) in [("g1", false, 32i32), ("g2", true, 16)] {
            if std::env::var("ONLY").is_ok_and(|o| o != g) {
                continue;
            }
            let whole = gpu.pipeline(&format!("roof_ladder_{g}"));
            for threads in widths() {
                let lane = Lane::new(gpu, g2, threads);
                // The shipped kernel in one dispatch, or in six where the system kills one.
                let (mut w, _) = lane.time_of(&whole, top, -1, 0);
                if w.is_nan() {
                    let six = spans(top, 6);
                    let ran = |&(from, until): &(i32, i32)| {
                        !lane.time_of(&whole, from, until, 0).0.is_nan()
                    };
                    w = if six.iter().all(ran) { 0.0 } else { f64::NAN };
                }
                let want = lane.read();
                for kernel in ["rebuilt", "ladder", "far"] {
                    let pso = gpu.pipeline(&format!("roof_{kernel}_{g}"));
                    let mut line = format!("  {kernel:<7} {g} {threads:>6}:");
                    for &k in &cuts {
                        let spans = spans(top, k);
                        let ran = spans
                            .iter()
                            .all(|&(from, until)| !lane.time_of(&pso, from, until, 0).0.is_nan());
                        let same = ran && !w.is_nan() && lane.read() == want;
                        let (mut sum, mut best, mut longest) = (0.0, 0.0, 0.0f64);
                        for &(from, until) in &spans {
                            let (m, b) = lane.time(&pso, from, until);
                            sum += m;
                            best += b;
                            longest = longest.max(m);
                        }
                        line.push_str(&format!(
                            " | {k}: {:.3} ({:.3}) {:.1}{}",
                            sum * 1e6 / threads as f64,
                            best * 1e6 / threads as f64,
                            longest * 1e3,
                            if same { "" } else { " WRONG" }
                        ));
                    }
                    println!("{line}");
                }
            }
        }
    }

    pub fn main() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let want = |s: &str| args.is_empty() || args.iter().any(|a| a == s);
        let o = Options::from_env(Dialect::Msl);
        let src = source(&o);
        if want("counts") {
            counts(&src);
            if args.len() == 1 {
                return;
            }
        }
        let device = mtl::system_default().expect("no Metal device");
        let t = std::time::Instant::now();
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
        if want("field") {
            chains(
                &gpu,
                "field and point chains",
                &[
                    ("roof_mul_g1", false, 256, 1280),
                    ("roof_sqr_g1", false, 256, 1280),
                    ("roof_sum_g1", false, 1024, 9216),
                    ("roof_mul_g2", true, 128, 640),
                    ("roof_sqr_g2", true, 128, 640),
                    ("roof_sum_g2", true, 1024, 9216),
                    ("roof_dbl_g1", false, 32, 160),
                    ("roof_add_g1", false, 32, 160),
                    ("roof_dbl_g2", true, 16, 80),
                    ("roof_add_g2", true, 16, 80),
                ],
            );
        }
        if want("jacobian") {
            chains(
                &gpu,
                "the complete formulas beside chains of the incomplete Jacobian ones' operations",
                &[
                    ("roof_dbl_g1", false, 32, 160),
                    ("roof_jdbl_g1", false, 32, 160),
                    ("roof_add_g1", false, 32, 160),
                    ("roof_jmadd_g1", false, 32, 160),
                    ("roof_dbl_g2", true, 16, 80),
                    ("roof_jdbl_g2", true, 16, 80),
                    ("roof_add_g2", true, 16, 80),
                    ("roof_jmadd_g2", true, 16, 80),
                ],
            );
        }
        if want("scan") {
            chains(
                &gpu,
                "table reads",
                &[
                    ("roof_scan_g1", false, 64, 576),
                    ("roof_read_g1", false, 64, 576),
                    ("roof_scan_g2", true, 64, 576),
                    ("roof_read_g2", true, 64, 576),
                ],
            );
        }
        if want("pressure") {
            chains(
                &gpu,
                "the product chain beside a held table",
                &[
                    ("roof_mul_g1", false, 256, 1280),
                    ("roof_held_g1", false, 256, 1280),
                    ("roof_mul_g2", true, 128, 640),
                    ("roof_held_g2", true, 128, 640),
                ],
            );
        }
        if want("ladder") {
            ladder(&gpu);
        }
        if args.iter().any(|a| a == "cut") {
            cut(&gpu);
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    probe::main();
    #[cfg(not(target_os = "macos"))]
    eprintln!("bls_secret_roof needs Metal");
}
