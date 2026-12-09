# BLS12-381 CPU proving on a c7i.2xlarge: baseline, trace, intrinsics, segments, 2026-12-09 UTC

Phases 0 to 3 of the intrinsic workflow for `BlsCpuBackend`. Measurement only; prover
source is `480a8922`. Box: c7i.2xlarge, Xeon Platinum 8488C (Sapphire Rapids), 4 cores
x 2 threads, L2 2 MiB/core, L3 105 MiB, 15 GiB, kernel 7.0.0-1021-aws, rustc 1.100.1,
native builds on the box. Rayon pool 8. All timing from 18:25 to 18:45 UTC with the
box idle apart from the run (load averages in the tables are the run's own). An
earlier run3 by another session (17:37 to 17:50) overlapped two of my LTO builds; its
2079 ms at 301k for this source is a loaded number, not a baseline.

Tools: `crates/groth16/examples/bls_cpu_trace.rs` (counts, segments, `ntt LOG`),
`crates/msm/examples/bls_intrinsics.rs`, `bench/aws/bls-x86-baseline.sh`.

## Artifacts

The box's own circom 2.2.2 builds (`~/bench/artifacts/bls12381`, `gen-bls.log`; snarkjs
0.7.5 zkeys on `bls_19.ptau`), not `bench/artifacts-bls12381` (those are about half the
size under the same names).

| variant | constraints | domain |
|---|---|---|
| js_1x1_d8 | 7,211 | 2^13 |
| js_2x2_d16 | 21,811 | 2^15 |
| js_2x2_d32 | 38,451 | 2^16 |
| js_8x8_d32 | 151,005 (n_vars 151,288) | 2^18 |
| js_16x16_d32 | 301,077 (n_vars 301,640) | 2^19 |

## Phase 0. Baseline against taceo

`bls-x86-baseline.sh`, 5 rounds, rotating order. Warm: 4 proofs a process, first one
dropped, so n = 15; snarkrs `bench --mode warm` verifies each with our verifier and the
first with snarkjs, taceo's last proof goes through snarkjs. Cold: one process a proof
timed from outside (zkey parse included), every proof through snarkjs, n = 5. snarkrs is
the `+adx,+bmi2` build. `taceo` is the box's stock wrapper (taceo-groth16 0.2.3, ark 0.6,
no RUSTFLAGS); `taceo-native` is the same source with `-C target-cpu=native`, which turns
on ark-ff's mulx/adx assembly. Medians in ms.

| variant | snarkrs warm | snarkrs cold | taceo warm | taceo cold | taceo-native warm | taceo-native cold | taceo-native / snarkrs warm |
|---|---|---|---|---|---|---|---|
| js_1x1_d8 | 68.1 | 91.3 | 113.0 | 124.3 | 96.0 | 107.4 | 1.41 |
| js_2x2_d16 | 185.7 | 228.4 | 299.0 | 317.4 | 249.0 | 281.3 | 1.34 |
| js_2x2_d32 | 270.0 | 325.4 | 509.0 | 562.9 | 439.0 | 484.7 | 1.63 |
| js_8x8_d32 | 839.0 | 1016.4 | 1613.0 | 1802.8 | 1387.0 | 1609.8 | 1.65 |
| js_16x16_d32 | 1630.7 | 2004.7 | 3040.0 | 3436.6 | 2577.0 | 3030.6 | 1.58 |

BN254 control, js_16x16_d32 (same build, same harness): snarkrs warm 385.1, cold 557.8;
taceo 1583 / 1891; taceo-native 1459 / 1720. BLS costs snarkrs 4.2x BN254 at 301k.

The earlier session's run of pre-IFMA snarkrs without adx (4007 ms warm at 301k) is
now 1631 ms.

Build flags, snarkrs warm, 4 interleaved rounds x 5 kept proofs (n = 20):

| build | 151k | 301k |
|---|---|---|
| generic | 851.0 | 1619.6 |
| +adx,+bmi2 | 825.2 | 1570.8 |
| target-cpu=native | 835.5 | 1611.1 |

Within 3%: the MSM fill is IFMA by runtime detection in every build, and LLVM already
emits mulx for the portable u128 multiply.

taceo-native stage split from its debug spans (8 warm proofs, last one): 301k witness
map 254 ms (coset FFTs 231), MSM phase about 2.3 s (A, B1, B2, H, L concurrent); 151k
130 ms (FFTs 118), MSMs about 1.3 s.

## Phase 1. Trace, js_16x16_d32 at 8 threads

From `bls_cpu_trace DIR counts`. Model field costs (stated, not measured) per F (Fq on
G1, Fq2 = 3 Fq mul / 2 Fq sqr on G2): batched affine add 2M + 1S plus 3 Fq mul of the
shared inversion's chains (G2 adds 6 for norms and `inv_from_norm`); XYZZ madd 8M + 2S,
add 12M + 2S, dbl 6M + 4S. Witness: 0.8% zero, 0.1% one.

| segment | work | bytes |
|---|---|---|
| 0 gather | A nnz 145,566, B nnz 141,947; 278,807 Fr mul + 524,288 for C | 48 MiB written, random 32 B witness reads |
| 1 NTT x3 (join) | per vector n/2 log n x 2 butterflies + n coset: 10.49 M Fr mul; 31.5 M total | 5 wide passes each way over 16 MiB + 1 fused pass; ~352 MiB per vector |
| 2 pointwise | 524,288 Fr mul | 48 MiB read, 16 MiB written |
| 3 MSMs (4 joined) | see below | |
| 4 assemble | constant | |

MSMs, each planned for the whole pool although the four run at once (Variable work):

| MSM | bases (inf) | GLV entries | c / windows / ranges | inserts | affine adds | inversions | retries | side madds | sum madds / adds | model Fq-mul | base rows gathered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A G1 | 301,640 (159,658) | 279,055 | 13 / 10 / 2 | 2.79 M | 2.60 M | 2,563 | 562 k | 115 k | 76 k / 94 k | 18.8 M | 340 MiB |
| B G1 | 301,640 (206,838) | 184,697 | 13 / 10 / 2 | 1.84 M | 1.70 M | 1,676 | 363 k | 74 k | 76 k / 91 k | 12.9 M | 225 MiB |
| B G2 | 301,640 (206,838) | 184,697 | 13 / 10 / 2 | 1.84 M | 1.70 M | 1,676 | 363 k | 74 k | 76 k / 91 k | 36.7 M | 450 MiB |
| H+L G1 merged | 825,893 (0) | 1,646,797 | 15 / 9 / 2 | 14.81 M | 13.17 M | 14,219 | 2.11 M | 1.38 M | 262 k / 303 k | 99.7 M | 1808 MiB |
| H alone | 524,288 | 1,048,576 | 15 / 9 / 2 | 9.43 M | 8.30 M | 8,975 | 1.32 M | 876 k | 262 k / 301 k | 65.4 M | 1152 MiB |
| L alone | 301,605 | 598,221 | 13 / 10 / 2 | 5.98 M | 5.70 M | 5,602 | 1.18 M | 199 k | 76 k / 103 k | 38.4 M | 730 MiB |

js_8x8_d32: A and B at c = 12 (11 windows, 2 ranges), H+L merged c = 13 (8.24 M inserts,
7.91 M affine adds, 257 k side madds, 52.6 M model Fq-mul).

By window, the top window holds only `129 - (windows - 1) c` bits: 12 at c = 13, 9 at
c = 15 and at c = 12. Its digits fill 2^11 or 2^8 of the 2^(c-1) buckets, so with a
batch of 1024 it conflicts on nearly every insert:

| plan | retries % by window, low to high | side madds % |
|---|---|---|
| c 13 (4096 buckets) | 15-16 in windows 0-8, 57-58 in the top | 1-3, top 18-19 |
| c 15 (16384 buckets) | 3-4, top 100 | 0, top 83 |
| c 12 (2048 buckets, 151k A and B) | 33-35, top 99 | 7-8, top 82-83 |

A side madd is a scalar XYZZ madd (raw Fq, not IFMA). At 301k H+L the top window alone
sends 1.37 M inserts down that path.

Parallel structure: stage 0 par chunks of 1024 rows; stage 1 three NTTs joined, each
over the whole pool; MSMs `join(join(A, B2), join(B1, HL))`, each MSM `windows x ranges`
tasks (20, 20, 20, 18 at 301k) on one pool, then a serial window combine and Horner
(117-120 doublings). The top-level calls inject from the main thread (7.3 us each).

## Phase 2. Intrinsics (`bls_intrinsics`, REPS 7, medians)

Field, ns per op. 1T throughput is eight interleaved chains; all-thread is mul over the
8-thread pool. Two builds (native, generic), shown native / generic.

| type | mul latency | 1T mul | 1T sqr | 1T add | 1T sub | all-thread mul |
|---|---|---|---|---|---|---|
| Fq raw | 46.8 / 46.8 | 51.8 / 48.3 | 48.1 / 47.1 | 8.4 / 6.8 | 6.1 / 5.9 | 12.8 / 11.6 |
| Fq ark-ff | 37.9 / 45.5 | 36.8 / 36.2 | 35.7 / 33.2 | 3.6 / 3.8 | 3.0 / 3.2 | 10.1 / 9.5 |
| Fq2 raw | 158 / 165 | 181 / 178 | 114 / 117 | 16.3 / 13.6 | 11.5 / 11.6 | 41.7 / 45.6 |
| Fq2 ark-ff | 143 / 145 | 144 / 145 | 109 / 102 | 10.6 / 9.8 | 8.8 / 9.0 | 29.3 / 32.1 |
| Fr raw | 24.1 / 24.9 | 20.0 / 19.3 | 18.9 / 18.0 | 8.2 / 3.9 | 3.4 / 3.4 | 4.75 / 4.75 |
| Fr ark-ff | 20.1 / 19.0 | 18.4 / 17.9 | 18.6 / 17.9 | 2.1 / 2.2 | 2.1 / 2.0 | 5.5 / 4.5 |
| Fq IFMA, per lane | 14.6 / 14.8 (8-lane chain) | 16.0 / 13.9 | 7.6 / 7.5 | 1.4 / 1.3 | 1.5 / 1.3 | 4.6 / 3.2 |

The raw BLS Fq multiply is 1.3-1.4x slower than ark-ff's on this CPU, in both builds;
raw Fq add 2x. IFMA mul throughput equals its single-chain latency and sqr is twice as
fast as mul, so four interleaved chains do not overlap the mul (a dependency or register
spill limit, not the IFMA port).

Points, ns: G1 XYZZ madd 1T 548 / 532, all-thread 151 / 176; add 752 / 731, all 209 / 245;
dbl latency 450. G2 madd 1780 / 1856, all 498 / 572; add 2569 / 2627, all 704 / 808; dbl
1572.

Scalar batched fill (`BucketFill`, 16 inserts per bucket, uniform digits), ns per insert:
G1 1T 368-396, all-thread 120-125 (incl. running sum); running sum 1.27-1.72 us per
bucket 1T. G2 1T 1068-1130, all 369-380; running sum 4.45-6.0 us per bucket.

Whole MSM, dense random scalars, ms (IFMA / scalar fill via `G16_BLS_MSM_IFMA=0`):
G1 2^16 106 / 183, 2^18 250 / 568, 2^20 1086-1192 / 2339; G2 2^16 330 / 539, 2^18
714-730 / 1679. 2^18 to 2^20 is 4.35x for 4x points: the c = 15 plan again.

Memory: sequential read 1T 70 GB/s at 1 MiB, 34 at 4 MiB, 12 at 128 MiB+; all threads
120 GB/s at 32 MiB, 48-51 GB/s from DRAM. Random 128 B row gather, all threads: 0.36 ns
at 1 MiB, 1.0-1.6 at 4 MiB, 2.1-3.5 at 32 MiB, 5.7-6.0 at 128 MiB, 10.2-11.2 at 512 MiB+
(11.5 GB/s). The H+L rows are 211 MiB, so every base read is a DRAM-latency gather.

rayon, 8 threads: from the main thread an empty join 7.3 us, a 16-task par_iter 9.5-9.7
us, broadcast 10.9-11.6 us; from a pool thread 155-210 ns, 3.7 us, 1.8-2.0 us.

NTT, one `intt_coset_ntt` (BLS scalar raw Fr) against BN254's `CpuNtt` (IFMA), ms:
2^19 72.5 vs 18.8 (x3 joined 213 vs 52); 2^18 33.5 vs 8.8 (x3 101 vs 25). 3.9x.

## Phase 3. Segments, each alone over the whole pool

`bls_cpu_trace DIR segments`, native build, 6 rounds rotating plus a warm-up, two
passes alternating sizes; every proof verified against vkey.json and the first of each
pass by snarkjs 0.7.5. Medians, ms, pass 1 / pass 2.

| segment | 151k | 301k | ratio | entries ratio |
|---|---|---|---|---|
| prove (whole) | 877 / 854 | 1688 / 1640 | 1.94 | |
| gather (in prove) | 4.9 / 5.4 | 9.6 / 9.5 | 1.9 | 2.0 |
| NTT x3 (in prove) | 104 / 102 | 209 / 213 | 2.07 | 2.0 |
| NTT x1 alone | 34.8 / 35.1 | 73.4 / 73.1 | 2.09 | |
| pointwise | 1.7 / 1.8 | 3.2 / 3.4 | 1.9 | 2.0 |
| MSMs (in prove, joined) | 761 / 746 | 1462 / 1416 | 1.91 | |
| msm A | 117 / 116 | 154 / 155 | 1.33 | 1.99 |
| msm B1 | 84 / 83 | 116 / 117 | 1.40 | 1.99 |
| msm B2 | 251 / 251 | 327 / 321 | 1.29 | 1.99 |
| msm H+L merged | 357 / 369 | 948 / 947 | 2.61 | 2.00 |
| msm H alone | 248 / 247 | 640 / 633 | 2.57 | 2.00 |
| msm L alone | 158 / 157 | 280 / 278 | 1.77 | 1.99 |
| assemble | 0.45 | 0.4 | flat | |

Additivity: the four MSMs alone sum to 809 (151k) and 1545 (301k) ms against 754 and
1439 joined, so joining saves 5-7%. NTT x3 is 2.9x NTT x1: no overlap either. Stages sum
to the proof within 2%.

Per insert, in thread-ns (wall x 8 / inserts): 301k A 442, B1 503, B2 1405, H+L 512, H
540, L 373; 151k A 605, B1 652, B2 1973, H+L 352, H 378, L 419.

Check of the c = 15 hypothesis: the same 301k run with `RAYON_NUM_THREADS=16` (which
makes `window_size` pick c = 13 for H+L) gives H+L 685 ms (from 948), H 449 (from 636),
while A, B1, B2 got slower from the extra ranges (210, 163, 486) on an oversubscribed
pool; whole proof 1604 ms.

## Mac M2 Max (aarch64 asm), for reference only

Shared Mac, load averages 7 to 21 during the run, 12 threads,
`bench/artifacts-bls12381` (70,357 and 140,261 constraints, domains 2^17 and 2^18).
Medians, ms, pass 1 / pass 2.

| segment | js_8x8_d32 | js_16x16_d32 |
|---|---|---|
| prove | 691 / 758 | 1392 / 1171 |
| NTT x1 / x3 | 18 / 48, 27 / 54 | 38 / 100, 28 / 69 |
| msm A / B1 / B2 | 106 / 71 / 206, 98 / 72 / 272 | 196 / 119 / 396, 155 / 130 / 356 |
| msm H+L / H / L | 338 / 179 / 103, 257 / 210 / 113 | 579 / 353 / 192, 445 / 266 / 144 |
| MSMs in prove | 644 / 667 | 1260 / 1058 |

Field at load 7: Fq raw mul 1T 31.9 ns (ark 37.2), Fq2 111 (ark 132), Fr 14.7 (ark
17.9); all-thread Fq 5.3-7.3 ns. NTT 2^19 BLS 38.3 vs BN254 30.0 ms (no IFMA on either).
DRAM sequential 117-120 GB/s, random 128 B row 2.8 ns all-thread at 2 GiB. rayon empty
join 16-18 us from outside, 23 ns inside.
