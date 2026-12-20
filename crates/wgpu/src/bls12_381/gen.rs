//! The BLS12-381 WGSL: one integer module (stages 0 to 4 and the MSM digit sort) and one
//! point module per group (stages 5 to 9's curve half).
//!
//! The field and curve preludes are `snarkrs_gpu_layout::bls12_381::emit`'s, so nothing
//! here carries a modulus. What this file adds is the kernels around them.
//!
//! # The point kernels, and the one rule they are written to
//!
//! WebKit 323560 and the iPhone device loss before it were several inlined point-operation
//! call sites in one kernel over a 256-byte struct; BLS G1 XYZZ is 192 bytes and G2 384. So
//! every point kernel here holds **exactly one** call to `bls_gN_vm`, inside its loop, and
//! picks the operation (`PT_ADD`, `PT_MADD`, `PT_DBL`) as data. `tests/bls12_381_wgsl.rs`
//! counts the call sites in every emitted entry point.
//!
//! The MSM is a counting sort followed by one segmented sum, used three ways (and a fourth
//! time before the sort, keyed by value, when the witness is grouped):
//!
//! * `seg0` walks the sorted entries in fixed-length slices, one thread a slice, with a
//!   mixed addition per entry. A bucket run that lies inside one slice is complete and is
//!   written to its bucket; a run that crosses a slice edge leaves a partial in one of the
//!   slice's two spill slots, keyed by the bucket. The slots come out sorted by key. It can
//!   run as several dispatches, each a few entries of every slice, a slice's sum kept on
//!   the device between them (`SegP`), which is how a browser's submissions are cut.
//!   `segx` is the same walk over XYZZ points with a full addition: a grouped witness's
//!   sums as bases (`super::msm`).
//! * `segp` is the same walk over (key, point) slots with a full addition, so the spill
//!   slots of one level are the entries of the next, until one slice holds them all. A
//!   bucket that 100,000 scalars equal to 1 land in costs a tree, not a serial chain, and
//!   no shape of witness needs a special case.
//! * `reduce` turns each window's buckets into a few partial window sums (running sums
//!   over a range of buckets, then `lo * S` by double-and-add), keyed by window, and
//!   `segp` again folds those into one point per window.
//!
//! The host reads one point per window and does the Horner combination.

use snarkrs_gpu_layout::bls12_381::emit::{self, Dialect, Group, Options};

/// Threads per workgroup in every kernel but the scan and the NTT's local pass.
pub const WG: u32 = 64;
/// Threads per workgroup of the two scan kernels.
pub const WG_SCAN: u32 = 256;
/// Counts one `scan_blocks` workgroup prefix-sums: 16 per thread.
pub const SCAN_BLOCK: u32 = WG_SCAN * 16;
/// The key of an unused spill slot.
pub const EMPTY: u32 = u32::MAX;
/// Largest NTT block the local pass holds in workgroup memory: 256 `Fr`, 8 KiB.
pub const NTT_LOCAL_MAX_LOG: u32 = 8;

/// Entry points of the integer module.
pub mod entry {
    pub const TO_STD: &str = "bls_to_std";
    pub const GATHER: &str = "bls_gather";
    pub const DIF_WIDE: &str = "bls_ntt_dif_wide";
    pub const DIT_WIDE: &str = "bls_ntt_dit_wide";
    pub const DIF_WIDE4: &str = "bls_ntt_dif_wide4";
    pub const DIT_WIDE4: &str = "bls_ntt_dit_wide4";
    pub const NTT_LOCAL: &str = "bls_ntt_local";
    pub const POINTWISE: &str = "bls_pointwise";
    pub const COUNT: &str = "bls_count";
    pub const SCAN_BLOCKS: &str = "bls_scan_blocks";
    pub const SCAN_TOP: &str = "bls_scan_top";
    pub const SCATTER: &str = "bls_scatter";
}

/// Point module entry point for `g`: `seg0`, `segx`, `segp` or `reduce`.
pub fn point_entry(g: Group, which: &str) -> String {
    format!("{}_{which}", g.lo())
}

/// Binding numbers, unique within each module so one layout per entry point can list just
/// what that entry point reads.
pub mod bind {
    // integer module
    pub const TS_SRC: u32 = 0;
    pub const TS_DST: u32 = 1;
    pub const TS_P: u32 = 2;
    pub const G_RP: u32 = 3;
    pub const G_SV: u32 = 4;
    pub const G_VAL: u32 = 5;
    pub const G_W: u32 = 6;
    pub const G_A: u32 = 7;
    pub const G_B: u32 = 8;
    pub const G_C: u32 = 9;
    pub const G_P: u32 = 10;
    pub const N_X: u32 = 11;
    pub const N_TW: u32 = 12;
    pub const N_TWI: u32 = 13;
    pub const N_COSET: u32 = 14;
    pub const N_P: u32 = 15;
    pub const PW_A: u32 = 16;
    pub const PW_B: u32 = 17;
    pub const PW_C: u32 = 18;
    pub const PW_H: u32 = 19;
    pub const PW_P: u32 = 20;
    pub const D_SA: u32 = 21;
    pub const D_SB: u32 = 22;
    pub const D_CNT: u32 = 23;
    pub const D_P: u32 = 24;
    pub const S_CNT: u32 = 25;
    pub const S_OFF: u32 = 26;
    pub const S_BLK: u32 = 27;
    pub const S_TOT: u32 = 28;
    pub const S_P: u32 = 29;
    pub const X_OFF: u32 = 30;
    pub const X_BLK: u32 = 31;
    pub const X_FILL: u32 = 32;
    pub const X_KEYS: u32 = 33;
    pub const X_ENT: u32 = 34;
    pub const G_ORDER: u32 = 35;
    // point modules
    pub const KEYS: u32 = 0;
    pub const ENT: u32 = 1;
    pub const BASES: u32 = 2;
    pub const TOT: u32 = 3;
    pub const OUT: u32 = 4;
    pub const SKEYS: u32 = 5;
    pub const SPTS: u32 = 6;
    pub const SP: u32 = 7;
    pub const PKEYS: u32 = 8;
    pub const PPTS: u32 = 9;
    pub const BK: u32 = 10;
    pub const CNTR: u32 = 11;
    pub const RP: u32 = 12;
    pub const XB: u32 = 13;
    pub const STATE: u32 = 14;
}

/// The emitter options this backend generates with: the WGSL defaults (microcoded points,
/// one-site `Fq2`, rolled `Fq` multiply), with the `G16_BLS_*` knobs applied natively.
pub fn options() -> Options {
    Options::from_env(Dialect::Wgsl)
}

fn fill(template: &str, subs: &[(&str, String)]) -> String {
    let mut s = template.to_string();
    for (k, v) in subs {
        s = s.replace(k, v);
    }
    debug_assert!(!s.contains("{{"), "unfilled placeholder");
    s
}

const LIN: &str = r#"
fn bls_lin(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, wg: u32) -> u32 {
    return (wid.y * nwg.x + wid.x) * wg + lid;
}
"#;

const INT: &str = r#"
// ---- stage 0 prologue: the witness, Montgomery to standard form for the MSM digits ----
struct ToStdP { n: u32, p1: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding({{TS_SRC}}) var<storage, read> TS_SRC: array<BlsFr>;
@group(0) @binding({{TS_DST}}) var<storage, read_write> TS_DST: array<BlsFr>;
@group(0) @binding({{TS_P}}) var<uniform> TS_P: ToStdP;

@compute @workgroup_size({{WG}})
fn bls_to_std(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    let i = bls_lin(wid, nwg, lid, {{WG}}u);
    if (i >= TS_P.n) { return; }
    TS_DST[i] = bls_fr_from_mont(TS_SRC[i]);
}

// ---- stage 0: A.w, B.w and their product, one thread a row ----
// G_RP holds A's row pointers then B's; G_SV holds (signal, value id) pairs, A's then B's.
// Thread t takes row G_ORDER[t], the rows by their terms: the threads that run together
// then loop about as long as each other, where one long row held every row beside it.
// `cw` 1 (constant work) multiplies every term, with no zero or one shortcut.
struct GatherP { n: u32, rows_a: u32, rows_b: u32, rp_b: u32, cw: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding({{G_RP}}) var<storage, read> G_RP: array<u32>;
@group(0) @binding({{G_SV}}) var<storage, read> G_SV: array<vec2<u32>>;
@group(0) @binding({{G_VAL}}) var<storage, read> G_VAL: array<BlsFr>;
@group(0) @binding({{G_W}}) var<storage, read> G_W: array<BlsFr>;
@group(0) @binding({{G_A}}) var<storage, read_write> G_A: array<BlsFr>;
@group(0) @binding({{G_B}}) var<storage, read_write> G_B: array<BlsFr>;
@group(0) @binding({{G_C}}) var<storage, read_write> G_C: array<BlsFr>;
@group(0) @binding({{G_P}}) var<uniform> G_P: GatherP;
@group(0) @binding({{G_ORDER}}) var<storage, read> G_ORDER: array<u32>;

fn bls_gather_row(lo: u32, hi: u32) -> BlsFr {
    var acc = bls_fr_zero();
    let one = bls_fr_one();
    for (var k = lo; k < hi; k = k + 1u) {
        let sv = G_SV[k];
        let x = G_W[sv.x];
        let v = G_VAL[sv.y];
        if (G_P.cw == 1u) {
            acc = bls_fr_add(acc, bls_fr_mul(v, x));
            continue;
        }
        if (bls_fr_is_zero(x)) { continue; }
        if (bls_fr_eq(x, one)) {
            acc = bls_fr_add(acc, v);
        } else {
            acc = bls_fr_add(acc, bls_fr_mul(v, x));
        }
    }
    return acc;
}

@compute @workgroup_size({{WG}})
fn bls_gather(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= G_P.n) { return; }
    let r = G_ORDER[t];
    var a = bls_fr_zero();
    var b = bls_fr_zero();
    if (r < G_P.rows_a) { a = bls_gather_row(G_RP[r], G_RP[r + 1u]); }
    if (r < G_P.rows_b) { b = bls_gather_row(G_RP[G_P.rp_b + r], G_RP[G_P.rp_b + r + 1u]); }
    G_A[r] = a;
    G_B[r] = b;
    G_C[r] = bls_fr_mul(a, b);
}

// ---- stages 1 to 3: decimation in frequency inverse, coset scale, decimation in time ----
// Wide passes: one butterfly a thread at block length `len`; twiddle `w^(j n / len)`.
// `inv` 1 stops the local pass after its scale and stores standard form: a gnark key's
// fourth inverse, which leaves H as coefficients.
struct NttP { n: u32, len: u32, inv: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding({{N_X}}) var<storage, read_write> N_X: array<BlsFr>;
@group(0) @binding({{N_TW}}) var<storage, read> N_TW: array<BlsFr>;
@group(0) @binding({{N_TWI}}) var<storage, read> N_TWI: array<BlsFr>;
@group(0) @binding({{N_COSET}}) var<storage, read> N_COSET: array<BlsFr>;
@group(0) @binding({{N_P}}) var<uniform> N_P: NttP;

@compute @workgroup_size({{WG}})
fn bls_ntt_dif_wide(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                    @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= N_P.n / 2u) { return; }
    let m = N_P.len / 2u;
    let j = t % m;
    let i0 = (t / m) * N_P.len + j;
    let i1 = i0 + m;
    let u = N_X[i0];
    let v = N_X[i1];
    N_X[i0] = bls_fr_add(u, v);
    N_X[i1] = bls_fr_mul(bls_fr_sub(u, v), N_TWI[j * (N_P.n / N_P.len)]);
}

@compute @workgroup_size({{WG}})
fn bls_ntt_dit_wide(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                    @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= N_P.n / 2u) { return; }
    let m = N_P.len / 2u;
    let j = t % m;
    let i0 = (t / m) * N_P.len + j;
    let i1 = i0 + m;
    let u = N_X[i0];
    let v = bls_fr_mul(N_X[i1], N_TW[j * (N_P.n / N_P.len)]);
    N_X[i0] = bls_fr_add(u, v);
    N_X[i1] = bls_fr_sub(u, v);
}

// Two wide passes in one dispatch: block length `len` then `len / 2` (inverse), or `len / 2`
// then `len` (forward), four elements a thread, so a pair of passes reads and writes the
// vector once.
@compute @workgroup_size({{WG}})
fn bls_ntt_dif_wide4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                     @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= N_P.n / 4u) { return; }
    let q = N_P.len / 4u;
    let j = t % q;
    let e0 = (t / q) * N_P.len + j;
    let s1 = N_P.n / N_P.len;
    var x0 = N_X[e0];
    var x1 = N_X[e0 + q];
    var x2 = N_X[e0 + 2u * q];
    var x3 = N_X[e0 + 3u * q];
    let a0 = bls_fr_add(x0, x2);
    let a2 = bls_fr_mul(bls_fr_sub(x0, x2), N_TWI[j * s1]);
    let a1 = bls_fr_add(x1, x3);
    let a3 = bls_fr_mul(bls_fr_sub(x1, x3), N_TWI[(j + q) * s1]);
    let w = N_TWI[j * 2u * s1];
    N_X[e0] = bls_fr_add(a0, a1);
    N_X[e0 + q] = bls_fr_mul(bls_fr_sub(a0, a1), w);
    N_X[e0 + 2u * q] = bls_fr_add(a2, a3);
    N_X[e0 + 3u * q] = bls_fr_mul(bls_fr_sub(a2, a3), w);
}

@compute @workgroup_size({{WG}})
fn bls_ntt_dit_wide4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                     @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= N_P.n / 4u) { return; }
    let q = N_P.len / 4u;
    let j = t % q;
    let e0 = (t / q) * N_P.len + j;
    let s1 = N_P.n / N_P.len;
    let w = N_TW[j * 2u * s1];
    let x0 = N_X[e0];
    let x1 = bls_fr_mul(N_X[e0 + q], w);
    let x2 = N_X[e0 + 2u * q];
    let x3 = bls_fr_mul(N_X[e0 + 3u * q], w);
    let a0 = bls_fr_add(x0, x1);
    let a1 = bls_fr_sub(x0, x1);
    let a2 = bls_fr_mul(bls_fr_add(x2, x3), N_TW[j * s1]);
    let a3 = bls_fr_mul(bls_fr_sub(x2, x3), N_TW[(j + q) * s1]);
    N_X[e0] = bls_fr_add(a0, a2);
    N_X[e0 + 2u * q] = bls_fr_sub(a0, a2);
    N_X[e0 + q] = bls_fr_add(a1, a3);
    N_X[e0 + 3u * q] = bls_fr_sub(a1, a3);
}

// The last log2(BL) inverse passes, the coset scale and the first log2(BL) forward passes
// on one contiguous block of BL elements in workgroup memory.
var<workgroup> NL: array<BlsFr, {{BL}}>;

@compute @workgroup_size({{BLH}})
fn bls_ntt_local(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                 @builtin(local_invocation_index) lid: u32) {
    let base = (wid.y * nwg.x + wid.x) * {{BL}}u;
    let n = N_P.n;
    NL[lid] = N_X[base + lid];
    NL[lid + {{BLH}}u] = N_X[base + lid + {{BLH}}u];
    workgroupBarrier();
    var len = {{BL}}u;
    loop {
        if (len < 2u) { break; }
        let m = len / 2u;
        let j = lid % m;
        let i0 = (lid / m) * len + j;
        let i1 = i0 + m;
        let u = NL[i0];
        let v = NL[i1];
        NL[i0] = bls_fr_add(u, v);
        NL[i1] = bls_fr_mul(bls_fr_sub(u, v), N_TWI[j * (n / len)]);
        workgroupBarrier();
        len = len / 2u;
    }
    NL[lid] = bls_fr_mul(NL[lid], N_COSET[base + lid]);
    NL[lid + {{BLH}}u] = bls_fr_mul(NL[lid + {{BLH}}u], N_COSET[base + lid + {{BLH}}u]);
    if (N_P.inv == 1u) {
        N_X[base + lid] = bls_fr_from_mont(NL[lid]);
        N_X[base + lid + {{BLH}}u] = bls_fr_from_mont(NL[lid + {{BLH}}u]);
        return;
    }
    workgroupBarrier();
    len = 2u;
    loop {
        if (len > {{BL}}u) { break; }
        let m = len / 2u;
        let j = lid % m;
        let i0 = (lid / m) * len + j;
        let i1 = i0 + m;
        let u = NL[i0];
        let v = bls_fr_mul(NL[i1], N_TW[j * (n / len)]);
        NL[i0] = bls_fr_add(u, v);
        NL[i1] = bls_fr_sub(u, v);
        workgroupBarrier();
        len = len * 2u;
    }
    N_X[base + lid] = NL[lid];
    N_X[base + lid + {{BLH}}u] = NL[lid + {{BLH}}u];
}

// ---- stage 4: H = A*B - C on the coset, written in standard form for the MSM ----
// `mont` 1 writes it in Montgomery form, for a gnark key's fourth inverse to take on.
struct PwP { n: u32, mont: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding({{PW_A}}) var<storage, read> PW_A: array<BlsFr>;
@group(0) @binding({{PW_B}}) var<storage, read> PW_B: array<BlsFr>;
@group(0) @binding({{PW_C}}) var<storage, read> PW_C: array<BlsFr>;
@group(0) @binding({{PW_H}}) var<storage, read_write> PW_H: array<BlsFr>;
@group(0) @binding({{PW_P}}) var<uniform> PW_P: PwP;

@compute @workgroup_size({{WG}})
fn bls_pointwise(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                 @builtin(local_invocation_index) lid: u32) {
    let i = bls_lin(wid, nwg, lid, {{WG}}u);
    if (i >= PW_P.n) { return; }
    let d = bls_fr_sub(bls_fr_mul(PW_A[i], PW_B[i]), PW_C[i]);
    if (PW_P.mont == 1u) {
        PW_H[i] = d;
    } else {
        PW_H[i] = bls_fr_from_mont(d);
    }
}

// ---- stages 5 to 9, digit half: signed windows, counted, scanned and scattered ----
// Scalar `g` of a job is SA[g] below n1 and SB[sb_off + g - n1] above, both standard form.
// Digit w of s: b = bits [w c, w c + c), d = b - 2^c [b >= 2^(c-1)] + bit (w c - 1). The top
// window never borrows: W c >= 256 and every scalar is below r < 2^255.
// `cw` 1 (constant work) gives every scalar an entry in every window, zero ones included:
// a zero digit goes to its window's dummy bucket, key nw nb + w, which no reduce reads.
struct DigP { len: u32, start: u32, n1: u32, sb_off: u32, c: u32, nw: u32, nb: u32, cw: u32 }
@group(0) @binding({{D_SA}}) var<storage, read> D_SA: array<BlsFr>;
@group(0) @binding({{D_SB}}) var<storage, read> D_SB: array<BlsFr>;
@group(0) @binding({{D_CNT}}) var<storage, read_write> D_CNT: array<atomic<u32>>;
@group(0) @binding({{D_P}}) var<uniform> D_P: DigP;

fn bls_scalar(g: u32) -> array<u32, 8> {
    if (g < D_P.n1) { return D_SA[g].v; }
    return D_SB[D_P.sb_off + g - D_P.n1].v;
}

fn bls_bits(s: array<u32, 8>, off: u32, c: u32) -> u32 {
    if (off >= 256u) { return 0u; }
    let li = off >> 5u;
    let sh = off & 31u;
    var x = s[li] >> sh;
    if (sh + c > 32u && li < 7u) { x = x | (s[li + 1u] << (32u - sh)); }
    return x & ((1u << c) - 1u);
}

// Signed digit as (magnitude, negative); magnitude 0 is no entry.
fn bls_digit(s: array<u32, 8>, w: u32, c: u32) -> vec2<u32> {
    let b = bls_bits(s, w * c, c);
    var carry = 0u;
    if (w > 0u) { carry = bls_bits(s, w * c - 1u, 1u); }
    let half = 1u << (c - 1u);
    if (b >= half) {
        // b - 2^c + carry, in [-2^(c-1), 0]
        return vec2<u32>((1u << c) - b - carry, 1u);
    }
    return vec2<u32>(b + carry, 0u);
}

fn bls_scalar_is_zero(s: array<u32, 8>) -> bool {
    return (s[0] | s[1] | s[2] | s[3] | s[4] | s[5] | s[6] | s[7]) == 0u;
}

// The key of digit `d` in window `w`, or BLS_NO_KEY for none.
const BLS_NO_KEY: u32 = 0xffffffffu;
fn bls_key(d: vec2<u32>, w: u32) -> u32 {
    if (d.x != 0u) { return w * D_P.nb + d.x - 1u; }
    if (D_P.cw == 1u) { return D_P.nw * D_P.nb + w; }
    return BLS_NO_KEY;
}

@compute @workgroup_size({{WG}})
fn bls_count(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
             @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= D_P.len) { return; }
    let s = bls_scalar(D_P.start + t);
    if (D_P.cw == 0u && bls_scalar_is_zero(s)) { return; }
    for (var w = 0u; w < D_P.nw; w = w + 1u) {
        let k = bls_key(bls_digit(s, w, D_P.c), w);
        if (k != BLS_NO_KEY) { atomicAdd(&D_CNT[k], 1u); }
    }
}

struct ScanP { k: u32, nblk: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding({{S_CNT}}) var<storage, read> S_CNT: array<u32>;
@group(0) @binding({{S_OFF}}) var<storage, read_write> S_OFF: array<u32>;
@group(0) @binding({{S_BLK}}) var<storage, read_write> S_BLK: array<u32>;
@group(0) @binding({{S_TOT}}) var<storage, read_write> S_TOT: array<u32>;
@group(0) @binding({{S_P}}) var<uniform> S_P: ScanP;
var<workgroup> SS: array<u32, {{WG_SCAN}}>;

// Hillis-Steele over the workgroup; returns the inclusive prefix of `x` at `lid`.
fn bls_wg_scan(lid: u32, x: u32) -> u32 {
    SS[lid] = x;
    workgroupBarrier();
    var off = 1u;
    loop {
        if (off >= {{WG_SCAN}}u) { break; }
        var y = 0u;
        if (lid >= off) { y = SS[lid - off]; }
        workgroupBarrier();
        SS[lid] = SS[lid] + y;
        workgroupBarrier();
        off = off * 2u;
    }
    return SS[lid];
}

// Exclusive prefix of the counts inside each block of {{SCAN_BLOCK}}, and the block totals.
@compute @workgroup_size({{WG_SCAN}})
fn bls_scan_blocks(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                   @builtin(local_invocation_index) lid: u32) {
    let g = wid.y * nwg.x + wid.x;
    let base = g * {{SCAN_BLOCK}}u + lid * 16u;
    var loc: array<u32, 16>;
    var sum = 0u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let k = base + i;
        var v = 0u;
        if (k < S_P.k) { v = S_CNT[k]; }
        loc[i] = sum;
        sum = sum + v;
    }
    let incl = bls_wg_scan(lid, sum);
    let excl = incl - sum;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let k = base + i;
        if (k < S_P.k) { S_OFF[k] = excl + loc[i]; }
    }
    if (lid == {{WG_SCAN}}u - 1u) { S_BLK[g] = incl; }
}

// Exclusive prefix of the block totals, in place, and the grand total in S_TOT[0].
@compute @workgroup_size({{WG_SCAN}})
fn bls_scan_top(@builtin(local_invocation_index) lid: u32) {
    let per = (S_P.nblk + {{WG_SCAN}}u - 1u) / {{WG_SCAN}}u;
    let base = lid * per;
    var sum = 0u;
    for (var i = 0u; i < per; i = i + 1u) {
        let k = base + i;
        if (k < S_P.nblk) { sum = sum + S_BLK[k]; }
    }
    let incl = bls_wg_scan(lid, sum);
    var run = incl - sum;
    for (var i = 0u; i < per; i = i + 1u) {
        let k = base + i;
        if (k < S_P.nblk) {
            let v = S_BLK[k];
            S_BLK[k] = run;
            run = run + v;
        }
    }
    if (lid == {{WG_SCAN}}u - 1u) { S_TOT[0] = incl; }
}

@group(0) @binding({{X_OFF}}) var<storage, read> X_OFF: array<u32>;
@group(0) @binding({{X_BLK}}) var<storage, read> X_BLK: array<u32>;
@group(0) @binding({{X_FILL}}) var<storage, read_write> X_FILL: array<atomic<u32>>;
@group(0) @binding({{X_KEYS}}) var<storage, read_write> X_KEYS: array<u32>;
@group(0) @binding({{X_ENT}}) var<storage, read_write> X_ENT: array<u32>;

// Every nonzero digit to its bucket's run: the key, and the scalar's index with the sign
// in bit 31. Order inside a run is whatever the atomics give; the sums do not care.
@compute @workgroup_size({{WG}})
fn bls_scatter(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
               @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= D_P.len) { return; }
    let s = bls_scalar(D_P.start + t);
    if (D_P.cw == 0u && bls_scalar_is_zero(s)) { return; }
    for (var w = 0u; w < D_P.nw; w = w + 1u) {
        let d = bls_digit(s, w, D_P.c);
        let k = bls_key(d, w);
        if (k != BLS_NO_KEY) {
            let pos = X_OFF[k] + X_BLK[k / {{SCAN_BLOCK}}u] + atomicAdd(&X_FILL[k], 1u);
            X_KEYS[pos] = k;
            X_ENT[pos] = t | (d.y << 31u);
        }
    }
}
"#;

/// The integer module: witness conversion, gather, NTT, stage 4 and the digit sort, with
/// the NTT's local block `2^local_log` elements (at most [`NTT_LOCAL_MAX_LOG`]).
pub fn int_module(o: &Options, local_log: u32) -> String {
    assert!((1..=NTT_LOCAL_MAX_LOG).contains(&local_log));
    let bl = 1u32 << local_log;
    let mut s = format!("// snarkrs-wgpu BLS12-381 integer module, NTT block {bl}\n");
    s.push_str(&emit::field(Dialect::Wgsl, o));
    s.push_str(LIN);
    let b = |v: u32| v.to_string();
    use bind::*;
    s.push_str(&fill(
        INT,
        &[
            ("{{TS_SRC}}", b(TS_SRC)),
            ("{{TS_DST}}", b(TS_DST)),
            ("{{TS_P}}", b(TS_P)),
            ("{{G_RP}}", b(G_RP)),
            ("{{G_SV}}", b(G_SV)),
            ("{{G_VAL}}", b(G_VAL)),
            ("{{G_W}}", b(G_W)),
            ("{{G_A}}", b(G_A)),
            ("{{G_B}}", b(G_B)),
            ("{{G_C}}", b(G_C)),
            ("{{G_P}}", b(G_P)),
            ("{{G_ORDER}}", b(G_ORDER)),
            ("{{N_X}}", b(N_X)),
            ("{{N_TW}}", b(N_TW)),
            ("{{N_TWI}}", b(N_TWI)),
            ("{{N_COSET}}", b(N_COSET)),
            ("{{N_P}}", b(N_P)),
            ("{{PW_A}}", b(PW_A)),
            ("{{PW_B}}", b(PW_B)),
            ("{{PW_C}}", b(PW_C)),
            ("{{PW_H}}", b(PW_H)),
            ("{{PW_P}}", b(PW_P)),
            ("{{D_SA}}", b(D_SA)),
            ("{{D_SB}}", b(D_SB)),
            ("{{D_CNT}}", b(D_CNT)),
            ("{{D_P}}", b(D_P)),
            ("{{S_CNT}}", b(S_CNT)),
            ("{{S_OFF}}", b(S_OFF)),
            ("{{S_BLK}}", b(S_BLK)),
            ("{{S_TOT}}", b(S_TOT)),
            ("{{S_P}}", b(S_P)),
            ("{{X_OFF}}", b(X_OFF)),
            ("{{X_BLK}}", b(X_BLK)),
            ("{{X_FILL}}", b(X_FILL)),
            ("{{X_KEYS}}", b(X_KEYS)),
            ("{{X_ENT}}", b(X_ENT)),
            ("{{SCAN_BLOCK}}", b(SCAN_BLOCK)),
            ("{{WG_SCAN}}", b(WG_SCAN)),
            ("{{WG}}", b(WG)),
            ("{{BLH}}", b(bl / 2)),
            ("{{BL}}", b(bl)),
        ],
    ));
    s
}

/// `seg0` and `segx`: one walk, two ways to load an entry's point.
const SEG: &str = r#"{{DOC}}
@compute @workgroup_size({{WG}})
fn {{G}}_{{NAME}}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= SP.slices) { return; }
    let st = SP.soff + t;
    if (SP.i0 == 0u) {
        SKEYS[2u * st] = BLS_EMPTY;
        SKEYS[2u * st + 1u] = BLS_EMPTY;
    }
    let total = min(TOT[0], SP.m);
    let start = t * SP.l;
    if (start >= total) { return; }
    let end = min(start + SP.l, total);
    // This dispatch's entries of the slice; an earlier one may have reached its end.
    let ia = start + SP.i0;
    if (SP.i0 > 0u && ia >= end) { return; }
    let ib = min(start + (SP.i1 & 0x3fffffffu), end);
    let cp = start > 0u && KEYS[start - 1u] == KEYS[start];
    let cn = end < total && KEYS[end] == KEYS[end - 1u];
    var cur = KEYS[start];
    var acc = {{G}}_zero();
    var first = true;
    if (SP.i0 > 0u) {
        // The keys are sorted, so the run in hand is the slice's first if it has its key.
        cur = KEYS[ia - 1u];
        first = cur == KEYS[start];
        acc = STATE[2u * st + ((SP.i1 >> 30u) & 1u)];
    }
    var i = ia;
    loop {
        let at_end = i == end;
        if (i == ib && !at_end) {
            STATE[2u * st + (SP.i1 >> 31u)] = acc;
            break;
        }
        var k = cur;
        if (!at_end) { k = KEYS[i]; }
        if (at_end || k != cur) {
            if (first && cp) {
                SKEYS[2u * st] = SP.a + cur;
                SPTS[2u * st] = acc;
                if (at_end && cn) {
                    SKEYS[2u * st + 1u] = SP.a + cur;
                    SPTS[2u * st + 1u] = {{G}}_zero();
                }
            } else if (at_end && cn) {
                SKEYS[2u * st + 1u] = SP.a + cur;
                SPTS[2u * st + 1u] = acc;
            } else {
                OUT[SP.a + cur] = acc;
            }
            if (at_end) { break; }
            cur = k;
            acc = {{G}}_zero();
            first = false;
        }
        let e = ENT[i];
{{LOAD}}
        if ((e >> 31u) != 0u) { b.y = {{F}}_neg(b.y); }
        acc = {{G}}_vm({{KIND}}u, acc, b);
        i = i + 1u;
    }
}

"#;

const POINTS: &str = r#"
const BLS_EMPTY: u32 = 0xffffffffu;
// A level 0 can be several dispatches, cut in time: one runs entries [i0, i1) of every
// slice, and a slice it leaves unfinished keeps its sum in STATE, which the next takes up.
// STATE has two halves: a dispatch reads the one bit 30 of `i1` names and writes the one
// bit 31 names, which `Steps::settle` sets so that no dispatch of a submission writes what
// the submission's first reads. Slice t's slots are at `soff + t` and its keys
// `a + key`, so the level 0s of several jobs fill one run of slots and buckets and share
// the levels after. For `segp`, `a` is 1 under constant work.
struct SegP { l: u32, m: u32, slices: u32, coff: u32, a: u32, i0: u32, i1: u32, soff: u32 }
@group(0) @binding({{KEYS}}) var<storage, read> KEYS: array<u32>;
@group(0) @binding({{ENT}}) var<storage, read> ENT: array<u32>;
@group(0) @binding({{BASES}}) var<storage, read> BASES: array<{{AFF}}>;
@group(0) @binding({{TOT}}) var<storage, read> TOT: array<u32>;
@group(0) @binding({{OUT}}) var<storage, read_write> OUT: array<{{PT}}>;
@group(0) @binding({{SKEYS}}) var<storage, read_write> SKEYS: array<u32>;
@group(0) @binding({{SPTS}}) var<storage, read_write> SPTS: array<{{PT}}>;
@group(0) @binding({{SP}}) var<uniform> SP: SegP;
@group(0) @binding({{PKEYS}}) var<storage, read> PKEYS: array<u32>;
@group(0) @binding({{PPTS}}) var<storage, read> PPTS: array<{{PT}}>;
@group(0) @binding({{XB}}) var<storage, read> XB: array<{{PT}}>;
@group(0) @binding({{STATE}}) var<storage, read_write> STATE: array<{{PT}}>;

{{SEG0}}{{SEGX}}// Levels 1 and up: the same walk over (key, point) slots with full additions. A run keyed
// BLS_EMPTY is never written, and adds nothing unless `cw` (constant work) is 1, when every
// slot costs its addition and an empty one's result is dropped.
@compute @workgroup_size({{WG}})
fn {{G}}_segp(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= SP.slices) { return; }
    SKEYS[2u * t] = BLS_EMPTY;
    SKEYS[2u * t + 1u] = BLS_EMPTY;
    let total = SP.m;
    let start = t * SP.l;
    if (start >= total) { return; }
    let end = min(start + SP.l, total);
    let cp = start > 0u && PKEYS[start - 1u] == PKEYS[start];
    let cn = end < total && PKEYS[end] == PKEYS[end - 1u];
    var cur = PKEYS[start];
    var acc = {{G}}_zero();
    var first = true;
    var i = start;
    loop {
        let at_end = i == end;
        var k = cur;
        if (!at_end) { k = PKEYS[i]; }
        if (at_end || k != cur) {
            if (cur != BLS_EMPTY) {
                if (first && cp) {
                    SKEYS[2u * t] = cur;
                    SPTS[2u * t] = acc;
                    if (at_end && cn) {
                        SKEYS[2u * t + 1u] = cur;
                        SPTS[2u * t + 1u] = {{G}}_zero();
                    }
                } else if (at_end && cn) {
                    SKEYS[2u * t + 1u] = cur;
                    SPTS[2u * t + 1u] = acc;
                } else {
                    OUT[cur] = acc;
                }
            }
            if (at_end) { break; }
            cur = k;
            acc = {{G}}_zero();
            first = false;
        }
        if (cur != BLS_EMPTY || SP.a == 1u) {
            let r = {{G}}_vm(0u, acc, PPTS[i]);
            if (cur != BLS_EMPTY) { acc = r; }
        }
        i = i + 1u;
    }
}

// Window reduction, one thread a range [lo, hi) of one window's buckets: running sums
// S and T from the top (T = sum (k - lo + 1) B_k), then lo * S by double-and-add, then
// T + lo * S, keyed by the window. One vm call site; the step picks kind and operands. An
// empty bucket adds nothing unless `cw` (constant work) is 1, when it adds the identity.
// `jobs` jobs' buckets back to back, `kstride` keys a job, under one sort's counts: thread t
// is job (t / groups) / nw, window (t / groups) % nw, and its slot's key is t / groups.
struct RedP { nb: u32, groups: u32, range: u32, nw: u32, cw: u32, jobs: u32, kstride: u32, p7: u32 }
@group(0) @binding({{BK}}) var<storage, read> BK: array<{{PT}}>;
@group(0) @binding({{CNTR}}) var<storage, read> CNTR: array<u32>;
@group(0) @binding({{RP}}) var<uniform> RP: RedP;

@compute @workgroup_size({{WG}})
fn {{G}}_reduce(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                @builtin(local_invocation_index) lid: u32) {
    let t = bls_lin(wid, nwg, lid, {{WG}}u);
    if (t >= RP.jobs * RP.nw * RP.groups) { return; }
    let wj = t / RP.groups;
    let w = wj % RP.nw;
    let kb = (wj / RP.nw) * RP.kstride + w * RP.nb;
    let lo = (t % RP.groups) * RP.range;
    let hi = min(lo + RP.range, RP.nb);
    var s = {{G}}_zero();
    var acc = {{G}}_zero();
    var m = {{G}}_zero();
    var k = max(hi, lo);
    var phase = 0u;
    var bit = 0u;
    loop {
        var kind = 0u;
        var a: {{PT}};
        var b: {{PT}};
        var dst = 0u;
        if (phase == 0u) {
            if (k == lo) {
                phase = 2u;
                bit = 32u - countLeadingZeros(lo);
                continue;
            }
            k = k - 1u;
            phase = 1u;
            let empty = CNTR[w * RP.nb + k] == 0u;
            if (empty && RP.cw == 0u) { continue; }
            a = s;
            b = BK[kb + k];
            if (empty) { b = {{G}}_zero(); }
        } else if (phase == 1u) {
            phase = 0u;
            a = acc;
            b = s;
            dst = 1u;
        } else if (phase == 2u) {
            if (bit == 0u) {
                phase = 4u;
                continue;
            }
            bit = bit - 1u;
            phase = 3u;
            kind = 2u;
            a = m;
            b = m;
            dst = 2u;
        } else if (phase == 3u) {
            phase = 2u;
            if (((lo >> bit) & 1u) == 0u) { continue; }
            a = m;
            b = s;
            dst = 2u;
        } else if (phase == 4u) {
            phase = 5u;
            a = acc;
            b = m;
            dst = 1u;
        } else {
            break;
        }
        let r = {{G}}_vm(kind, a, b);
        if (dst == 0u) { s = r; } else if (dst == 1u) { acc = r; } else { m = r; }
    }
    SKEYS[t] = wj;
    SPTS[t] = acc;
}
"#;

/// The point module for `g`: the field and curve preludes and `seg0`, `segx`, `segp`,
/// `reduce`.
pub fn point_module(o: &Options, g: Group) -> String {
    let mut s = format!("// snarkrs-wgpu BLS12-381 {} point module\n", g.lo());
    s.push_str(&emit::field(Dialect::Wgsl, o));
    s.push_str(&emit::curve(Dialect::Wgsl, o, g));
    s.push_str(LIN);
    let b = |v: u32| v.to_string();
    use bind::*;
    let seg = |name: &str, doc: &str, load: &str, kind: u32| {
        SEG.replace("{{NAME}}", name)
            .replace("{{DOC}}", doc)
            .replace("{{LOAD}}", load)
            .replace("{{KIND}}", &kind.to_string())
    };
    let seg0 = seg(
        "seg0",
        "// Level 0 of the segmented sum: slice t of the sorted entries, one mixed addition an entry,\n\
         // through the kernel's one vm call site.",
        "        let p = BASES[SP.coff + (e & 0x7fffffffu)];\n        var b: {{PT}};\n        \
         b.x = p.x;\n        b.y = p.y;",
        emit::PT_MADD,
    );
    let segx = seg(
        "segx",
        "// Level 0 over XYZZ points, a grouped witness's sums: the same walk, one full addition an\n\
         // entry.",
        "        var b = XB[SP.coff + (e & 0x7fffffffu)];",
        emit::PT_ADD,
    );
    s.push_str(&fill(
        POINTS,
        &[
            ("{{SEG0}}", seg0),
            ("{{SEGX}}", segx),
            ("{{XB}}", b(XB)),
            ("{{STATE}}", b(STATE)),
            ("{{KEYS}}", b(KEYS)),
            ("{{ENT}}", b(ENT)),
            ("{{BASES}}", b(BASES)),
            ("{{TOT}}", b(TOT)),
            ("{{OUT}}", b(OUT)),
            ("{{SKEYS}}", b(SKEYS)),
            ("{{SPTS}}", b(SPTS)),
            ("{{SP}}", b(SP)),
            ("{{PKEYS}}", b(PKEYS)),
            ("{{PPTS}}", b(PPTS)),
            ("{{BK}}", b(BK)),
            ("{{CNTR}}", b(CNTR)),
            ("{{RP}}", b(RP)),
            ("{{WG}}", b(WG)),
            ("{{AFF}}", g.aff().to_string()),
            ("{{PT}}", g.pt().to_string()),
            ("{{F}}", g.f().to_string()),
            ("{{G}}", g.lo().to_string()),
        ],
    ));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text between an entry point's head and the next `@compute` (or the end).
    fn body<'a>(src: &'a str, entry: &str) -> &'a str {
        let head = format!("fn {entry}(");
        let at = src.find(&head).expect("entry point present");
        let rest = &src[at..];
        let end = rest[1..].find("@compute").map_or(rest.len(), |e| e + 1);
        &rest[..end]
    }

    #[test]
    fn every_point_kernel_has_exactly_one_vm_call_site() {
        let o = Options::default_for(Dialect::Wgsl);
        for g in [Group::G1, Group::G2] {
            let src = point_module(&o, g);
            for which in ["seg0", "segx", "segp", "reduce"] {
                let e = point_entry(g, which);
                let b = body(&src, &e);
                let sites = b.matches(&format!("{}_vm(", g.lo())).count();
                assert_eq!(sites, 1, "{e} calls {}_vm {sites} times", g.lo());
                for other in ["_add(", "_madd(", "_dbl("] {
                    assert!(
                        !b.contains(&format!("{}{other}", g.lo())),
                        "{e} calls a point wrapper, a whole VM inlined"
                    );
                }
            }
        }
    }

    #[test]
    fn no_placeholder_survives() {
        let o = Options::default_for(Dialect::Wgsl);
        for lb in 1..=NTT_LOCAL_MAX_LOG {
            assert!(!int_module(&o, lb).contains("{{"));
        }
        for g in [Group::G1, Group::G2] {
            assert!(!point_module(&o, g).contains("{{"));
        }
    }
}
