# BLS12-381 proving on the M2 Max, CPU and Metal: baseline, trace, intrinsics, segments, 2026-12-18

Phases 0, 1 and 3 of the intrinsic workflow and the machine's intrinsics, for
`BlsCpuBackend` and `BlsMetalBackend`. Measurement only; prover source is `dba3e165`, the
probes are `0aaa59a2` on branch `bls-intrinsic`. Machine: Apple M2 Max, 8 performance
cores and 4 efficiency cores, 96 GiB, 38-core GPU, macOS 27.3 (26C62), rustc 1.99.1.
Caches by `sysctl`: L1d 128 KiB a P core and 64 KiB an E core, L2 16 MiB per cluster of 4
P cores (two clusters) and 4 MiB for the 4 E cores. Rayon pool 12.

The Mac was not quiet. From 21:45 to 22:45 local another project's `cargo test` and
`xcodebuild` loops and macOS indexing (`mediaanalysisd`, `mds_stores`, `photolibraryd`)
kept the one-minute load average between 8 and 200. Every table says its load. What that
does to each kind of number:

- GPU times (command buffer `GPUStartTime` to `GPUEndTime`) of the chains and of a
  proof's segments do not move with it: runs at load 9 and at load 150 agree within 1%.
  Buffers under 100 us can: at load 108 the 4 and 8 MiB device copies read 114 and 143
  GB/s where five other runs read 301 to 388.
- Single-thread CPU numbers do not move either (Fq mul 25.4 to 25.7 ns over eight runs).
- Saturated CPU numbers do. They are best-of-15 and still a lower bound on the hardware.
- CPU segments are six passes; the median of the pass medians, the quietest pass and the
  min are all given.

Tools: `crates/groth16/examples/bls_cpu_trace.rs` (CPU counts and segments),
`crates/metal/examples/bls_metal_trace.rs` (Metal counts and segments),
`crates/msm/examples/bls_intrinsics.rs` (CPU intrinsics),
`crates/metal/examples/bls_metal_intrinsics.rs` (GPU intrinsics), `snarkrs bench`.
Commands are at the end.

## Artifacts

`bench/artifacts-bls12381` (circom, snarkjs zkeys).

| variant | constraints | n_vars | public | domain | witness 0 / 1 / other |
|---|---|---|---|---|---|
| js_8x8_d32 | 70,357 | 70,640 | 18 | 2^17 | 1,163 / 105 / 69,372 |
| js_16x16_d32 | 140,261 | 140,824 | 34 | 2^18 | 2,316 / 216 / 138,292 |

The witness is dense (1.6% zero) but repeats values: 15,723 distinct among the 69,372,
23,994 among the 138,292. Distinct values grow 1.53x for 2x the constraints.

## Phase 0. End to end, warm

`snarkrs bench --mode warm`, 6 rounds interleaved (8x8 cpu, 8x8 metal, 16x16 cpu, 16x16
metal), 7 proofs a round, so n = 42 a cell. Every proof verified by our verifier, the
first of each of the 24 runs accepted by snarkjs 0.7.2. Load 47 to 95. ms.

| variant | cpu, median of round medians | p25 | min | metal, median of round medians | p25 | min |
|---|---|---|---|---|---|---|
| js_8x8_d32 | 292.4 | 276.8 | 249.8 | 74.5 | 73.5 | 72.4 |
| js_16x16_d32 | 512.6 | 486.8 | 465.0 | 128.4 | 127.3 | 126.7 |

Metal is 3.9x and 4.0x the CPU. Round medians: cpu 8x8 277 to 343, 16x16 494 to 574;
metal 8x8 73 to 88, 16x16 127 to 134. The trace's own proofs (below, later, load 25 to
125) give cpu 277.1 and 497.8, which is the better CPU baseline.

## Phase 1. Trace, CPU (`bls_cpu_trace DIR counts`)

Model field costs (stated, not measured) per F (Fq on G1, Fq2 = 3 Fq mul or 2 Fq sqr on
G2): batched affine add 2M + 1S plus 3 Fq mul of the shared inversion's chains (G2 adds
6); XYZZ madd 8M + 2S, add 12M + 2S, dbl 6M + 4S. On aarch64 the fill is the scalar
`BucketFill` on `mont_mul6` and `mont_sqr6` (`crates/field/src/bls12_381/raw/aarch64.rs`);
a bucket and a base slot are 96 B in G1 and 192 B in G2, and every base has two slots
(itself and its GLV image).

| segment | 2^17 | 2^18 | bytes (2^18) |
|---|---|---|---|
| 0 gather | A nnz 148,585, B nnz 222,169; 359,946 Fr mul + 131,072 for C | A nnz 296,489, B nnz 443,433; 718,338 + 262,144 | 24 MiB written, 739,922 random 32 B reads in a 4.3 MiB witness |
| 1 NTT x3 (join) | 2,228,224 butterflies and 2,490,368 Fr mul a vector, 7.47 M in all | 4,718,592 and 5,242,880 a vector, 15.73 M in all | 4 wide passes each way over 8 MiB + 1 fused sweep in 512 KiB blocks, 9 sweeps, 144 MiB a vector |
| 2 pointwise | 131,072 Fr mul | 262,144 Fr mul | 24 MiB read, 8 MiB written |
| 3 MSMs (4 joined) | below | below | |
| 4 assemble | constant | constant | |

MSMs, each planned for 6 threads (`msm_threads`, half the pool) and run on all 12:

| MSM | bases (inf) | GLV entries | c / windows / ranges (tasks) | bucket table a task | inserts | affine adds | inversions | retries | side madds | sum madds / adds | model Fq-mul | base rows read |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2^18 A G1 | 140,824 (1,187) | 274,348 | 13 / 10 / 2 (20) | 384 KiB | 2,740,547 | 2,656,496 | 2,642 | 438,695 | 4,861 | 79,190 / 79,115 | 17.9 M | 251 MiB |
| 2^18 B G1 | 140,824 (47,803) | 181,116 | 15 / 9 / 1 (9) | 1.5 MiB | 1,627,255 | 1,504,451 | 1,488 | 57,220 | 749 | 122,055 / 131,393 | 12.1 M | 149 MiB |
| 2^18 B G2 | 140,824 (47,803) | 181,116 | 15 / 9 / 1 (9) | 3 MiB | 1,627,255 | 1,504,451 | 1,488 | 57,220 | 749 | 122,055 / 131,393 | 34.3 M | 298 MiB |
| 2^18 H+L G1 merged | 402,933 (0) | 800,942 | 15 / 9 / 2 (18) | 1.5 MiB | 7,203,736 | 6,916,332 | 6,789 | 257,369 | 3,246 | 284,158 / 263,311 | 48.1 M | 660 MiB |
| 2^18 H alone | 262,144 | 524,288 | 15 / 9 / 2 (18) | 1.5 MiB | 4,716,908 | 4,432,748 | 4,354 | 159,819 | 0 | 284,160 / 262,656 | 33.1 M | 432 MiB |
| 2^18 L alone | 140,789 | 276,654 | 13 / 10 / 2 (20) | 384 KiB | 2,763,625 | 2,679,550 | 2,663 | 443,172 | 4,881 | 79,194 / 79,126 | 18.0 M | 253 MiB |
| 2^17 A G1 | 70,640 (595) | 137,621 | 15 / 9 / 1 (9) | 1.5 MiB | 1,237,018 | 1,114,304 | 1,109 | 48,343 | 237 | 122,477 / 131,425 | 9.8 M | 113 MiB |
| 2^17 B G1 | 70,640 (23,979) | 90,853 | 14 / 10 / 1 (10) | 768 KiB | 890,228 | 816,176 | 823 | 56,207 | 260 | 73,792 / 73,805 | 6.7 M | 82 MiB |
| 2^17 B G2 | 70,640 (23,979) | 90,853 | 14 / 10 / 1 (10) | 1.5 MiB | 890,228 | 816,176 | 823 | 56,207 | 260 | 73,792 / 73,805 | 18.9 M | 163 MiB |
| 2^17 H+L G1 merged | 201,693 (0) | 400,919 | 16 / 9 / 1 (9) | 3 MiB | 3,309,245 | 3,015,214 | 2,966 | 57,185 | 103 | 293,928 / 262,166 | 24.7 M | 303 MiB |
| 2^17 H alone | 131,072 | 262,144 | 13 / 10 / 2 (20) | 384 KiB | 2,621,064 | 2,541,778 | 2,522 | 406,960 | 46 | 79,240 / 77,859 | 17.1 M | 240 MiB |
| 2^17 L alone | 70,621 | 138,775 | 15 / 9 / 1 (9) | 1.5 MiB | 1,247,410 | 1,124,312 | 1,118 | 48,507 | 259 | 122,839 / 131,425 | 9.8 M | 114 MiB |

Every MSM also reads its scan once a window, 20 B an entry (2^18 H+L: 9 x 15.3 MiB), and
splits each nonzero scalar once (GLV). Retries are 15% of a window's inserts at c = 13
(24% in its 12-bit top window) and 2 to 7% at c = 14 to 16. The running sum is the part
that does not follow n: H+L's is 6.6 M of 24.7 M model Fq-mul at 2^17 and 6.5 M of 48.1 M
at 2^18, because c goes 16 then 15 and the bucket count halves as the ranges double.

Resident bases (2 slots a base): H+L 77 MiB, A 27 MiB, B1 27 MiB, B2 54 MiB at 2^18,
half that at 2^17. Bases are read in ascending index order inside a task.

Parallel structure: stage 0 par chunks of 1024 rows; stage 1 three transforms joined,
each over the whole pool; stage 2 a `par_iter`; MSMs `join(join(A, B2), join(B1, HL))`,
each `windows x ranges` tasks on the one pool, then a serial window combine and Horner
(117 to 128 doublings, 18 to 30 additions). No witness pack: the CPU reads `Fr` in place.

## Phase 1. Trace, Metal (`bls_metal_trace DIR counts`)

One attempt is one submission: every command buffer committed back to back on one queue,
one wait at the end, then the readbacks. B in G2 runs on the CPU beside it (the starting
share on the GPU is 0). Device sizes: Fr 32 B, G1 affine 96 B, G1 XYZZ 192 B, G2 twice
those.

| segment | 2^17 | 2^18 | bytes, launches (2^18) |
|---|---|---|---|
| 0 host pack | 70,640 entries classified and packed twice | 140,824 | 4.3 MiB Montgomery + 4.3 MiB standard + 2 lists of 0.5 MiB written to shared buffers; par chunks of 4096 |
| 1 host grouping | parallel sort of 69,372 indices by value; 15,723 groups | sort of 138,292; 23,994 groups | 1.4 MiB of members, starts, values |
| 2 gather | 359,946 Fr mul + 131,072 | 718,338 + 262,144 | 1 buffer, 1 dispatch of n threads; 739,922 random 32 B reads, 24 MiB written |
| 3 transforms x3 | 2,228,224 butterflies, 2,359,296 Fr mul a vector, pass batches 9 + 8 | 4,718,592 and 4,980,736, batches 9 + 9 | 3 buffers of 3 dispatches; 3 sweeps over 8 MiB in threadgroup blocks of 16 KiB; the last reads A and B and writes 8 MiB of H |
| 4a pre-sum | 208,099 mixed adds, 47,169 threads, chains of at most 32 | 414,843 mixed adds, 71,982 threads | 1 dispatch; 38 MiB of bases at member order (random in 12.9 MiB), 13.2 MiB of sums written |
| 4b witness plan digits | 15,723 points x 26 windows, twice; 407,416 entries | 23,994 x 24, twice; 570,824 entries | 4 dispatches; 4.4 MiB of entries |
| 4c witness accumulate (A, B1, L at once) | c 10, 512 buckets, slices of 32: 38,376 threads, 1,222,248 full XYZZ adds | c 11, 1024 buckets, slices of 64: 27,000 threads, 1,712,472 full adds | 314 MiB of 192 B pre-sums read by entry order; 73,728 bucket rows (13.5 MiB) |
| 4d witness merge | at most 38,376 spill adds | at most 27,000 | 3 dispatches |
| 4e witness reduce | 624 threadgroups of 32: 79,872 bucket adds, up to 179,712 dbl + 99,840 adds of lane offsets, 99,840 fold adds | 576 groups: 147,456 bucket adds, up to 184,320 dbl + 110,592 adds, 92,160 fold adds | 1 dispatch; 13.5 MiB read |
| 4f ones sums | 105 + 105 + 103 mixed adds | 216 + 216 + 214 | 3 dispatches of one threadgroup of 64 |
| 5a H digits | 131,072 x 20 windows, twice; 2,620,829 entries | 262,144 x 19, twice; 4,962,435 entries | 4 dispatches; 2 x 8 MiB of scalars read, 37.9 MiB of entries written |
| 5b H accumulate | c 13, 4096 buckets, 40,960 threads, 2,620,829 mixed adds | c 14, 8192 buckets, 77,824 threads, 4,962,435 mixed adds | 454 MiB of 96 B bases by entry order; 155,648 rows (28.5 MiB) |
| 5c H merge | at most 40,960 spill adds | at most 77,824 | 3 dispatches; the top window's rows by threadgroup |
| 5d H reduce | 160 groups of 32: 163,840 bucket adds, up to 61,440 dbl + 35,840 adds, 25,600 fold adds | 152 groups: 311,296 bucket adds, up to 63,232 dbl + 34,048 adds, 24,320 fold adds | 1 dispatch; 28.5 MiB read |
| 6 B in G2, CPU | 45,393 mixed G2 adds into 15,723 sums, one batch normalisation, GLV Pippenger over 15,723 scalars | 90,489 into 23,994, Pippenger over 23,994 | 16.6 MiB of bases; a thread beside the submission, rayon inside |
| 7 combine, host | 624 + 160 partials, 3 x 250 + 247 doublings | 576 + 152 partials, 3 x 253 + 252 doublings | 136 KiB read back |
| 8 assemble | constant | constant | |

Launches a proof: 13 command buffers as shipped at 2^18 (gather, three transforms, nine of
MSM work cut by a budget of 2^20 mixed additions), 9 at 2^17; about 45 dispatches and one
seal a buffer. Sync points: one (the wait on the buffers in order).

Entries a point: 23.8 of 24 windows on the witness plan, 18.9 of 19 on H's. The top window
uses 4 of 1024 buckets on the witness plan and 7 of 8192 on H's.

## Phase 2. Intrinsics, CPU (`bls_intrinsics`)

Field, ns per op, one P core, best of 15 (medians of 7 in three more runs agree within
2%). Latency is one dependent chain, throughput eight interleaved chains. Load 45 to 80.

| type | mul latency | mul | sqr | add | sub |
|---|---|---|---|---|---|
| Fq raw (`mont_mul6`, `mont_sqr6`) | 28.7 | 25.4 | 22.4 | 3.61 | 3.69 |
| Fq ark-ff | 30.2 | 29.7 | 26.8 | 2.50 | 3.91 |
| Fq2 raw | 91.3 | 88.8 | 58.0 | 4.51 | 4.55 |
| Fq2 ark-ff | 105.8 | 105.7 | 85.4 | 7.12 | 8.64 |
| Fr raw (`mont_mul4`) | 16.3 | 11.7 | 11.4 | 1.34 | 1.35 |
| Fr ark-ff | 16.0 | 14.3 | 13.6 | 1.37 | 2.33 |

Eight chains overlap the Fq multiply by 11% and Fr's by 28%; the Fq square is 12% under
the multiply. Raw Fq add is 1.4x ark-ff's.

Saturated, raw layer, ns per op over the pool (wall over all ops, every thread the same
work), the best of a best-of-15 run and three median-of-7 runs:

| pool | Fq mul | Fq sqr | Fq add | Fq2 mul | Fq2 sqr | Fr mul | Fr sqr | load |
|---|---|---|---|---|---|---|---|---|
| 4 threads | 6.58 (3.86x one) | 5.80 | 0.96 | 23.2 | 15.0 | 3.08 | 3.00 | 23 to 28 |
| 8 threads | 3.30 (7.7x) | 3.07 | 0.51 | 11.8 | 7.63 | 1.58 | 1.51 | 12 to 80 |
| 12 threads | 3.64 (7.0x) | 3.18 | 0.36 | 11.3 | 7.44 | 1.71 | 1.66 | 12 to 80 |
| 4 threads at background QoS (E cores) | 20.3 | 22.0 | 0.99 | 115 | 71.6 | 18.3 | 17.7 | 28 to 32 |

P and E: an E core under `taskpolicy -b` does Fq mul in 70.5 ns, Fq sqr in 61.5, Fr mul in
34.5, Fq2 mul in 343 (best of 15, one thread): 0.36, 0.36, 0.34 and 0.26 of a P core. The
second estimate is from the 12-thread pool with every thread timing itself over equal
work: the fastest thread takes 26.1 ns a Fq mul and the slowest 43.1 to 43.7, which is
what a thread that starts on an E core and is moved to a P core when the P threads finish
would take at 0.33 to 0.35 of P speed. So 12 threads on equal work finish no sooner than
8 (3.64 against 3.30 ns), and what the pool can do with stealing is about 8 + 4 x 0.35 =
9.4 P cores. That last figure is derived, not measured: the E cores were never free of
the indexing daemons.

Inversion and points, ns per op; 1T is one P core, best of 15, the pools as above:

| | 1T | 4 threads | 8 threads | 12 threads |
|---|---|---|---|---|
| Fq inversion, raw constant-time / ark-ff | 3,455 / 7,779 | | | |
| Fq batch inversion of 1024, an element (constant-time / vartime) | 84.5 / 82.7 | | 11.8 / 11.1 | 12.0 / 11.7 |
| Fq2 batch inversion of 1024, an element | 233.9 / 232.5 | | 31.2 / 30.9 | 28.7 / 28.2 |
| G1 XYZZ madd / add / dbl latency | 275.5 / 382.5 / 252.4 | 72.0 / 98.9 | 36.8 / 50.6 | 32.3 / 42.7 |
| G2 XYZZ madd / add / dbl latency | 862.5 / 1,212 / 722.3 | 221.8 / 315.3 | 113.0 / 164.1 | 97.7 / 142.9 |
| G1 `BucketFill` an insert (2048 / 16384 / 32768 buckets) | 182 / 180 / 184 | | 29.9 / 29.7 / 30.6 with the sum | 32.9 / 27.6 / 32.4 with the sum |
| G1 running sum a bucket | 661 to 663 | | | |
| G2 `BucketFill` an insert (2048 / 16384) | 510 / 508 | | 85.4 / 85.4 with the sum | 98.6 / 84.7 with the sum |
| G2 running sum a bucket | 2,057 to 2,171 | | | |

The fill probe is 16 inserts a bucket on uniform digits, batch 1024. One batched G1
insert is 7.1 Fq mul of time and a madd 10.8. The E-core point numbers under background
QoS are 2.4 to 4.6x a P core and scatter by 2x between runs; not tabulated.

Whole MSM on dense random scalars, ms, best of five runs (load 12 to 80): 12 threads G1
2^16 43.1, 2^18 145.2, 2^20 518.6; G2 2^16 121.3, 2^18 414.2. 8 threads G1 62.2, 181.1,
557.9; G2 177.8, 505.3.

Memory, best of 15. Up to 32 MiB every thread sweeps a table of its own of that size (a
task's buckets, a transform's block); above, one table is shared. GB/s read or copied
(copy traffic is twice the figure); gather is ns per random 96 B row, wall over all rows.

| table | where it sits | read 1T | 4T | 8T | 12T | copy 1T | 12T | gather 1T | 4T | 8T | 12T |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 KiB a thread | L1 | 109 | 397 | 681 | 595 | 64 | 122 | 0.64 | 0.17 | 0.15 | 0.12 |
| 1 MiB a thread | L2 | 91 | 341 | 423 | 494 | 61 | 119 | 1.40 | 0.38 | 0.30 | 0.23 |
| 4 MiB a thread | L2 (2 x 16 MiB holds 8) | 90 | 327 | 375 | 240 | 59 | 115 | 1.53 | 0.41 | 0.35 | 0.34 |
| 8 MiB a thread | L2 for 4 threads, past it for 8 | 87 | 238 | 160 | 135 | 61 | 114 | 1.44 | 0.60 | 0.95 | 0.86 |
| 32 MiB a thread | DRAM | 59 | 114 | 126 | 116 | 57 | 111 | 3.66 | 2.06 | 1.56 | 1.73 |
| 128 MiB shared | DRAM | 60 | 115 | 119 | 113 | 54 | 100 | 8.27 | 2.09 | 1.67 | 1.94 |
| 512 MiB shared | DRAM | 56 | 107 | 117 | 108 | 52 | 112 | 10.3 | 2.63 | 1.77 | 2.44 |
| 2 GiB shared | DRAM | 56 | 99 | 124 | 110 | 53 | 113 | 10.7 | 2.76 | 2.59 | 2.08 |

DRAM is 56 to 60 GB/s for one thread and 110 to 125 GB/s for all of them, read; a copy
moves about 105 GB/s of traffic on one thread and 220 on all. The step is at the L2:
eight threads on 4 MiB each (32 MiB, the two L2s) read 375 GB/s and on 8 MiB each 160. A
shared last-level cache size is not reported by `sysctl` and no plateau shows between 8
and 32 MiB a thread. What the prover touches: an Fr vector is 4 MiB (2^17) or 8 MiB
(2^18), three at once 12 or 24 MiB; a transform's fused block 512 KiB a thread; a task's
bucket table 384 KiB to 3 MiB (8 P threads' tables are 12 to 24 MiB of their 32 MiB of
L2 at 1.5 and 3 MiB; the 4 E threads' 4 MiB L2 holds neither); the bases 27 to 77 MiB an
MSM at 2^18, streamed.

rayon, 12 threads (load 12 to 217, so ranges): from the main thread an empty `join` 9.4 to
17.6 us, a 24-task `par_iter` 12.8 to 23.9 us, `broadcast` 21.8 to 37.4 us; from a pool
thread 14 to 39 ns, 0.26 to 2.7 us, 5.5 to 20 us. 8 threads from outside: 6.8 to 13.6 us,
20 to 23 us, 9 to 44 us.

NTT, one `intt_coset_ntt` against BN254's `CpuNtt`, ms (`bls_cpu_trace ntt`, load 159,
medians): 2^17 BLS 8.7 and three joined 20.7, BN254 6.9 and 17.9; 2^18 BLS 12.4 and 35.5,
BN254 10.7 and 30.0. The segment table's quieter figures are 6.1 and 12.8.

## Phase 2. Intrinsics, Metal (`bls_metal_intrinsics`)

The MSL is the emitter's prelude with the backend's options (`points=straight
fq2=inline fqmul=rolled`), 253 KiB, the code the kernels call. Dependent chains, one a
thread from 256 seeds, operation count held from 2^14 threads up. M op/s from GPU time,
median of 7, three runs at load 8 (two more at load 9 to 12 agree within 1%; G2 within
6%). The host's commit-to-completion time gives the same rates within 1 to 3%.

| op | 2^14 threads | 2^16 | 2^18 | 2^20 | one SIMD group (32 threads), ns a step |
|---|---|---|---|---|---|
| Fq mul | 1,705 | 1,707 | 1,971 | 2,029 | 3,037 |
| Fq sqr | 1,668 | 1,722 | 1,997 | 2,037 | 2,783 |
| Fq add | 21,564 | 21,685 | 25,042 | 25,812 | 233 |
| Fr mul | 3,846 | 4,092 | 4,721 | 4,876 | 1,002 |
| Fq2 mul | 459 | 497 | 574 | 592 | 10,210 |
| Fq2 sqr | 681 | 724 | 835 | 856 | 6,535 |
| G1 XYZZ madd | 126.5 | 145.0 | 171.3 | 177.0 | 46,042 |
| G1 XYZZ add | 88.6 | 99.1 | 112.5 | 104.4 | 64,263 |
| G1 XYZZ dbl | 141.6 | 158.0 | 184.7 | 193.0 | 38,733 |
| G2 XYZZ madd | 32.1 | 35.5 | 44.3 | 46.0 | 174,361 |
| G2 XYZZ add | 20.8 | 21.9 | 28.4 | 27.2 | 250,627 |
| G2 XYZZ dbl | 39.2 | 42.7 | 52.1 | 55.5 | 148,998 |

The GPU is 6.7x the saturated CPU on Fq mul (2,029 M/s against 304 on 8 threads) and 5.7x
on G1 madd (177 against 31 M/s on 12), but a single chain is 120x slower than a P core's
on Fq mul (3.0 us against 25 ns) and 167x on a G1 madd (46 us against 0.28). The rate
needs 2^18 threads to show: 2^14 threads give 70 to 85% of it. A Fq square costs what a
multiply does. The G1 madd is 11.5 Fq mul of GPU time and the full add 17.5 to 19.

Device memory, GPU time, median of 7, three runs. A 32 B element copied (a load, an add,
a store a word) or read (summed to one word a thread):

| elements | bytes | copy, GB/s read and as much written | read, GB/s | host's view of the copy |
|---|---|---|---|---|
| 2^17 | 4 MiB | 301 to 305 | 451 to 458 | 20 to 22 |
| 2^18 | 8 MiB | 337 to 388 | 553 to 678 | 39 to 42 |
| 2^20 | 32 MiB | 224 to 254 | 434 to 503 | 94 to 101 |
| 2^22 | 128 MiB | 185 to 192 | 331 to 348 | 143 to 146 |
| 2^24 | 512 MiB | 180 to 189 | 331 to 348 | 161 to 173 |

2^20 random 96 B rows: from a 6 MiB table 1,372 GB/s (0.07 ns a row), 24 MiB 948 to 982
(0.10), 96 MiB 319 to 407 (0.24 to 0.30), 384 MiB 243 to 293 (0.33 to 0.39). At the
proof's sizes a buffer's time is the launch, not the traffic: the host sees 20 GB/s on a
4 MiB copy the GPU finishes at 300.

Launch, us, medians of 210 (four runs):

| | host | GPU time |
|---|---|---|
| empty command buffer, commit and wait | 12.8 to 23.7 (best 9.5) | |
| one buffer, one encoder, one 1-thread dispatch | encode 3.2 to 3.9, commit and wait 106 to 122 | 3.0 to 3.1 |
| each more dispatch in the encoder (from 256 and 1024) | encode 0.12 to 0.14, wait 1.1 to 1.5 | 1.04 to 1.38 |
| each more encoder in the buffer | encode 0.29 to 0.32, wait 1.1 to 1.5 | 1.04 to 1.44 |
| each more command buffer, back to back (from 16 and 48) | encode 2.7 to 10.6, wait 5.0 to 17.3 | 2.97 to 3.12 |
| a no-op dispatch of 2^10 / 2^14 / 2^18 / 2^20 / 2^22 threads | 95 to 191 round trip | 3.1 / 3.3 / 4.3 / 8.4 / 25 |

A queue hands out 64 command buffers at most until one is released, so the per-buffer
slope stops at 48. A buffer of about 150 ms (the G2 add chain) was killed with `Impacting
Interactivity` four times in three runs of the probe; it runs again.

## Phase 3. Segments, CPU

`bls_cpu_trace DIR segments`, `ROUNDS=15` rotating, six passes alternating the two sizes
(load at each pass's start 125, 88, 61, 46, 34, 27 for 2^17 and 114, 77, 55, 39, 31, 25
for 2^18), 16 proofs a pass all verified against vkey.json, the first of each size
accepted by snarkjs 0.7.2. Each MSM alone runs over the whole pool under the plan the
proof gives it (6 threads). ms: median of the six pass medians / quietest pass / min.

| segment | 2^17 | 2^18 | ratio | counts ratio | thread-ns a unit, 2^17 / 2^18 |
|---|---|---|---|---|---|
| prove (whole) | 277.1 / 271.4 / 242.4 | 497.8 / 488.6 / 459.8 | 1.80 | | |
| gather (in prove) | 1.68 | 2.84 | 1.69 | 2.00 | 41 / 35 a Fr mul |
| NTT x3 (in prove) | 16.9 | 34.5 | 2.04 | 2.11 | 27 / 26 a Fr mul |
| NTT x3 alone | 16.7 / 16.3 / 15.5 | 34.7 / 34.0 / 31.5 | 2.08 | 2.11 | |
| NTT x1 alone | 6.1 / 6.0 / 5.7 | 12.8 / 12.2 / 11.8 | 2.10 | 2.11 | 29 / 29 a Fr mul |
| pointwise | 0.58 | 0.91 | 1.57 | 2.00 | 53 / 42 a Fr mul |
| MSMs (in prove, joined) | 258.8 | 459.5 | 1.78 | | |
| msm A | 46.4 / 44.1 / 42.9 | 74.4 / 73.4 / 69.1 | 1.60 | 2.22 | 450 / 326 an insert |
| msm B1 | 32.5 / 30.8 / 29.3 | 59.4 / 57.9 / 52.4 | 1.83 | 1.83 | 438 / 438 |
| msm B2 | 85.2 / 79.9 / 76.3 | 151.5 / 150.3 / 143.1 | 1.78 | 1.83 | 1,148 / 1,117 |
| msm H+L merged | 108.9 / 107.1 / 105.7 | 211.0 / 208.7 / 202.0 | 1.94 | 2.18 | 395 / 351 |
| msm H alone | 72.7 / 68.9 / 65.9 | 144.8 / 143.2 / 137.4 | 1.99 | 1.80 | 333 / 368 |
| msm L alone | 47.3 / 45.3 / 43.1 | 75.1 / 74.4 / 70.5 | 1.59 | 2.22 | 455 / 326 |
| assemble | 0.17 | 0.17 | flat | | |

Thread-ns is wall x 12 over the unit; at the 9.4 P cores the pool is worth, multiply by
0.78. An insert then costs 255 to 356 P-ns in G1 against the kernel's own 180 plus its
share of the running sum (207 for H+L at 2^18), and 875 to 899 in G2 against 508 plus the
sum (about 700 at 2^18).

Additivity: the four MSMs alone sum to 273.0 (2^17) and 496.3 (2^18) against 258.8 and
459.5 joined, so joining saves 5 and 7%. Three transforms joined take 2.7x one. Stages
sum to the proof: 278.0 against 277.1 and 497.9 against 497.8.

Not following n: A and L go 1.60x for 2.2x the inserts, because their plan moves from c
15 with one range (9 x 16,384 buckets) to c 13 with two (20 x 4,096), and the 2^17 plan
spends 3.1 M of its 9.8 M model Fq-mul on the running sum. H+L at 2^17 is c 16 with a
one-bit top window. Gather and pointwise are 1.6 to 1.7x for 2x and hold 3.7 ms between
them at 2^18.

An earlier set of six passes had each MSM alone planned for 12 threads, which is not the
proof's plan: A 79 to 109, B1 53 to 76, B2 143 to 194, H+L 216 to 272 at 2^18 (medians of
passes, load 13 to 200). Those are not used above.

## Phase 3. Segments, Metal

`bls_metal_trace DIR segments`: child processes in rotating order, 6 rounds x 5 proofs a
mode after 3 warm-ups, every proof verified against vkey.json, two passes alternating
sizes at load 95 to 160. `profile` is `G16_BLS_METAL_PROFILE=1` with
`G16_METAL_CB_TIMES=1`, which gives every kernel family command buffers of its own;
`shipped` is `G16_METAL_CB_TIMES=1` alone, the buffers as a proof cuts them; `plain` is
neither. A segment is the sum of its buffers' `GPUEndTime - GPUStartTime`, median over 30
proofs (the min is within 3% of it on every row). The two passes agree within 0.1 ms on
every GPU row. ms.

| segment (profile) | 2^17 | 2^18 | ratio | counts ratio | rate at 2^18 | against the chain rate |
|---|---|---|---|---|---|---|
| gather | 0.73 | 1.24 | 1.70 | 2.00 | 0.79 G Fr mul/s | 0.16 |
| transforms x3 | 2.37 | 4.86 | 2.05 | 2.11 | 3.07 G Fr mul/s | 0.63 |
| witness pre-sum | 1.49 | 3.21 | 2.15 | 1.99 | 129 M madd/s | 0.73 |
| witness digits | 0.09 | 0.12 | 1.3 | 1.40 | | |
| witness accumulate | 16.26 | 23.58 | 1.45 | 1.40 | 72.6 M full add/s | 0.65 to 0.70 |
| witness merge | 1.86 | 2.23 | 1.20 | | | |
| witness reduce | 4.58 | 5.36 | 1.17 | 1.85 rows, 1.16 point ops | about 100 M op/s | |
| ones sums | 1.50 | 1.77 | 1.18 | 2.06 | 0.59 ms a dispatch of 216 madds | |
| H digits | 0.34 | 0.63 | 1.85 | 1.89 | | |
| H accumulate | 27.28 | 51.36 | 1.88 | 1.89 | 96.6 M madd/s | 0.55 |
| H merge | 1.45 | 2.58 | 1.78 | | | |
| H reduce | 4.91 | 8.09 | 1.65 | 1.90 rows | about 50 M op/s | |
| GPU, sum of the segments | 62.86 | 105.03 | 1.67 | | | |
| a proof's buffers summed (19 and 21 buffers) | 63.01 | 105.17 | | | | |
| submission, first encode to last readback (host) | 64.94 | 107.20 | | | | |
| CPU B in G2 beside it | 42.98 | 72.97 | 1.70 | 1.53 groups, 1.99 madds | | |
| host before and after (grouping, plans, scratch, scrub) | 2.34 | 4.16 | | | | |
| host pack | 0.41 | 0.87 | | | | |
| assemble | 0.16 | 0.17 | | | | |
| prove, profile (median of round medians / min) | 68.1 / 67.6 | 113.7 / 111.0 | 1.67 | | | |
| prove, shipped | 73.9 / 72.7 | 128.5 / 126.8 | 1.74 | | | |
| prove, plain | 73.7 / 72.3 | 128.3 / 125.9 | 1.74 | | | |
| GPU, shipped, a proof's buffers summed (9 and 13 buffers) | 68.40 | 120.69 | | | | |

Additivity, profile at 2^18: segments 105.0, buffers 105.2, the host's view of the
submission 107.2 (2.0 of launch and readback over 21 buffers), plus 4.2 before and after
and 0.9 of pack and 0.2 of assemble is 112.5 against 113.7 proved. The GPU is busy for 92%
of the proof; B in G2 on the CPU finishes 34 ms before it (22 at 2^17).

Not additive: the same kernels over the same data take 120.7 ms of GPU time as shipped and
105.2 with the buffers cut between kernel families (68.4 and 63.0 at 2^17), and the proof
follows: 128.5 against 113.7, 73.9 against 68.1. The stage buffers are the same in both
(1.24 and 4.86). As shipped, the buffer that opens on the pre-sum takes 10.4 ms where
pre-sum, digits and the third of the accumulation it has room for are 3.2 + 0.1 + about
7.7, the seven that open on an accumulation take 93.4 where their kernels take about 77
apart, and the last (H's merge and reduce) takes 10.6 where those take 10.7. With only
the cuts `main` already had under the profile flag (before each merge and reduce) the
2^18 proof stays at 127.0 and the 2^17 one drops to 67.7. So where the cut falls matters,
by size, and the cause is not isolated here.

Flat in n: the ones sums (1.50 to 1.77 ms for 313 and 646 mixed additions, three dispatches
of one threadgroup, 0.5 to 0.6 ms each), the witness reduce (4.58 to 5.36 for 1.85x the
rows: its lanes' offset doublings and fold are 72 to 83% of its point ops and do not
grow), the witness merge, the witness digits. The witness plan with its pre-sum is 24.3
and 34.5 ms, 1.42x, because distinct values grow 1.53x and the windows go 26 to 24. The
ones sums are chain-bound: a thread adds 4 bases and the group of 64 folds in 6 levels,
which at one SIMD group's latencies (46 us a madd, 64 us an add) is 0.57 ms, the 0.59
measured, whatever the GPU's rate.

Against the intrinsics: the H accumulation runs at 0.55 of the madd chain rate, the witness
accumulation at 0.65 to 0.70 of the add chain rate, the transforms at 0.63 of the Fr mul
rate, the gather at 0.16. The H reduce does at most 0.43 M point operations in 8.1 ms.

Steering under load: when the CPU side was the one waited on (pass 1 at 2^17, load 150,
CPU B in G2 74.6 ms against 43.0), the backend moved a share of B in G2 to the GPU (145
permille by the end), where its accumulation alone takes 44 ms, and the round medians went
from 68 to 96 ms. 11 of that pass's 30 profiled proofs carried G2 buffers; 3 of 30 in pass
2. The table is pass 2 and counts only the segments most proofs have.

## Surprises

1. Cutting the MSM command buffers between kernel families is 15 ms (12%) off the 2^18
   Metal proof and 6 ms off the 2^17 one, in GPU time, with no kernel changed.
2. A single GPU chain is 120x slower than a P core. Anything on the device that is a
   short dependent chain (ones sums, lane offsets in the reduce, fat-row merges) costs
   by latency, 39 to 64 us a G1 step, not by the 100 to 190 M/s rates.
3. The 12-thread pool on equal work finishes no sooner than 8 threads; an E core is about
   0.35 of a P core on these multiplies.
4. `bls_cpu_trace` timed each MSM alone under a 12-thread plan while its counts, and the
   proof, use a 6-thread one. Fixed in `0aaa59a2`; the per-MSM times fell 2 to 10% and
   stopped scattering.
5. Under CPU load the Metal backend's steering moves G2 work onto the GPU, where a
   seventh of B in G2 costs about as much GPU time as the whole of H.

## Not measured

- A quiet machine. The saturated CPU numbers, the rayon costs and the E-core figures
  carry the load above; rerun `bls_intrinsics` with `BEST=1` when the Mac is idle.
- E cores alone at normal QoS: macOS gives no affinity, so `taskpolicy -b` (background
  QoS, shared with the indexing daemons) and the migration arithmetic stand in.
- The shared last-level cache size.
- Per-kernel GPU time inside one command buffer (counter sample buffers are not wired in);
  segments are whole buffers under the profile cuts, which themselves change the total.
- The host's grouping, plan and scrub apart from each other (4.2 ms together at 2^18), and
  the combine apart from the last wait.
- The bit-heavy synthetic circuit (`bls_bit_heavy`), constant work on either backend, and
  cold proofs.

## Commands

```sh
A=bench/artifacts-bls12381   # js_8x8_d32 and js_16x16_d32, each with circuit.zkey, circuit.wtns, vkey.json
cargo build --release --locked -p snarkrs --features metal
cargo build --release --locked -p snarkrs-groth16 -p snarkrs-msm -p snarkrs-metal --examples
E=target/release/examples
uptime; ps -Ao pid,pcpu,comm -r | head

# phase 0
for r in 1 2 3 4 5 6; do for v in js_8x8_d32 js_16x16_d32; do for b in cpu metal; do
  target/release/snarkrs bench --artifacts $A --variant $v --backend $b --mode warm --reps 7 \
    --csv bench-$b-$v-$r.csv --snarkjs $(which snarkjs)
done; done; done

# phase 1
$E/bls_cpu_trace $A/js_16x16_d32 counts
$E/bls_metal_trace $A/js_16x16_d32 counts

# intrinsics, CPU
BEST=1 REPS=15 $E/bls_intrinsics
BEST=1 REPS=15 RAYON_NUM_THREADS=8 $E/bls_intrinsics field inv binv point fill msm mem pool
BEST=1 REPS=15 RAYON_NUM_THREADS=4 $E/bls_intrinsics field point mem
BEST=1 REPS=15 RAYON_NUM_THREADS=4 taskpolicy -b $E/bls_intrinsics field inv binv point fill pool
$E/bls_cpu_trace ntt 18

# intrinsics, Metal
$E/bls_metal_intrinsics            # chain, mem, launch

# phase 3, each pass alternating the sizes
ROUNDS=15 PROOF_OUT=proof-cpu $E/bls_cpu_trace $A/js_16x16_d32 segments
snarkjs groth16 verify $A/js_16x16_d32/vkey.json proof-cpu/public.json proof-cpu/proof.json
$E/bls_metal_trace $A/js_16x16_d32 segments
# one proof's command buffers by hand
G16_BLS_METAL_PROFILE=1 G16_METAL_CB_TIMES=1 REPS=1 $E/bls_metal_trace $A/js_16x16_d32 child
```
