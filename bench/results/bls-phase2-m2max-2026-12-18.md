# BLS12-381 ceremony phase 2 on the M2 Max, CPU and Metal: baseline, trace, segments, 2026-12-18

Phases 0, 1 and 3 of the intrinsic workflow for the phase-2 commands, BLS12-381 only, on
the CPU engine and on `--backend metal`: `groth16 setup`, `zkey contribute`, `zkey beacon`,
`zkey verify r1cs` (exact and `--check=random`). Measurement only, nothing optimised.
Library source is main at `62ac0d3a`; the probes are `4cb79397`, `4835474b` and the commit
this note is in, on branch `bls-intrinsic`. It is the Mac's version of `bls-phase2-c7i-2026-12-10.md` and sits beside
`bls-prove-m2max-2026-12-18.md`, whose machine intrinsics (Fq, Fr, Fq2, point operations,
bucket fills, memory, the GPU's rates and launch costs) are not measured again here.

Machine: Apple M2 Max, 8 performance cores and 4 efficiency cores, 96 GiB, 38-core GPU,
macOS 27.3 (26C62), rustc 1.99.1, release profile, rayon pool 12. Inputs and outputs are in
the page cache.

The Mac was shared. Local time 22:57 to 00:35. Other sessions' `rustc`, `swift-frontend`
and a `bhai` agent, and macOS indexing (`mediaanalysisd`, `spotlightknowledged`,
`corespotlightd`), held the one-minute load average between 2 and 149. Every table says
its load; a "load before" figure includes the tail of our own previous block, so the
named processes say more than the number. What survives:

- GPU times (command buffer `GPUStartTime` to `GPUEndTime`, summed) do not move: the
  GPU sums of C, A, B1 and B2 agree within 2% over three passes at load 5 to 42 (5% on
  s16's A), and setup's within 1.2% over three runs. The secret key scale's moves up to
  5%, with its split.
- One-thread CPU numbers do not move (a G1 ladder 35.9 to 36.8 us in six runs).
- Whole-pool CPU segments: the large rows spread 3 to 7% between five or six passes at
  load 2 to 36 (A compose 10 to 12%). They are a median over the passes with the min
  beside it, and still an upper bound on a quiet machine.
- End-to-end CPU commands are the exposed ones: at load 14 to 149 the CPU's js18 medians
  rose 11 to 39% and Metal's 2 to 12% (Phase 0, run 2).

Tools: `crates/ceremony/examples/bls_ceremony_trace.rs` (`phase2-counts`: the CPU's op
counts; `phase2`: each CPU segment alone; `synth`; `subgroup`; `intrinsics`),
`crates/metal/examples/bls_cer_phase2.rs` (`counts`: what the device is sent; `segments`:
the device's segments beside the CPU's), `crates/metal/examples/bls_secret_steps.rs`
(pinned entropy), `crates/msm/examples/bls_ladder.rs`. Scripts and commands are at the end.

## Inputs

| tag | power | circuit | constraints | n_vars | public | coefficients | domain | zkey, B |
|---|---|---|---|---|---|---|---|---|
| js16 | 16 | js_4x4_d32 | 35,405 | 35,548 | 10 | 186,170 | 2^16 | 31,547,148 |
| s16 | 16 | synthetic, 60k | 60,000 | 60,006 | 2 | 420,003 | 2^16 | 53,575,640 |
| js18 | 18 | js_16x16_d32 | 140,261 | 140,824 | 34 | 739,922 | 2^18 | 125,319,084 |
| s18 | 18 | synthetic, 240k | 240,000 | 240,006 | 2 | 1,680,003 | 2^18 | 214,290,008 |

The ptau is `bench/ptau/bls12381_local_18.ptau` (453 MB, prepared) for all four; a power-16
circuit reads its 2^16 Lagrange blocks. It is the only BLS12-381 ptau on the machine, so
power 18 is the ceiling here and nothing above it was measured (the x86 note used 19).

js18 is `bench/artifacts-bls12381/js_16x16_d32/circuit.r1cs` (md5 `ff04981e...`). The
artifacts have no power-16 circuit (js_8x8_d32 is 2^17), so js16 is `JoinSplit(4, 4, 32,
64)` from `bench/circuits/joinsplit.circom`, compiled with circom 2.2.3 as
`gen-artifacts-bls12381.sh` compiles its js circuits (`-p bls12381 --r1cs --O2`; md5
`95cf5f93...`); the same compile of `JoinSplit(8, 8, 32, 64)` gives the artifact's
js_8x8_d32 r1cs byte for byte. The synthetic circuits are
`bls_ceremony_trace synth 60000` and `synth 240000`: constraint `j` defines wire `5 + j` as
C, A is a constant on ONE plus three earlier wires and B three more, every A and B
coefficient uniform in Fr, seeded. `s60k.r1cs` has the x86 note's md5 (`f9855908...`);
`s240k.r1cs` is `0b00122d...`.

Unlike the x86 note's js circuits, these have general coefficients in every section: on
js18 81% of C's terms, 55% of A's and 73% of B's go to a ladder (table in Phase 1). The
synthetic ones differ in shape, not kind: A and B have no unit terms at all, three terms a
sum, and one slot (wire ONE) of n_constraints + 1 terms that goes to a multiexp.

## Phase 0. Baseline

`p0.py TAG R1CS ROUNDS`: a round runs the five commands, each on `--backend cpu` and
`--backend metal` back to back, the order of the two alternating. Round 0 is the warm-up
and leaves the reference files (the CPU's `c0.zkey`, a contribution `c1.zkey`, the beacon's
`cb.zkey`). Wall and peak RSS from `wait4`. Run 1: 6 rounds, load 8 to 24, indexing daemons
only. Run 2: 5 rounds an hour later, load 3 to 149, another session compiling through js16
to js18.

Checks, each before its time was kept:

- `groth16 setup`: Metal's key `cmp`-equal to the CPU's, every round, all four inputs.
- `zkey beacon` (fixed hash, 2^10 iterations): Metal's key `cmp`-equal to the CPU's, every
  round.
- `zkey contribute` draws OS entropy beside `-e`, so two runs differ by design; every
  contribution, both backends, passes `zkey verify init`. With the entropy pinned
  (`bls_secret_steps zkey-contribute`) the CPU's and Metal's contributions are `cmp`-equal,
  3 of 3 on each input, and pass `zkey verify init`.
- `zkey verify r1cs` exits 0 on every run, both checks, both backends.
- snarkjs 0.7.2 `zkey verify` on the final key (`cb.zkey`, a contribution and a beacon):
  "ZKey Ok!" for js16 (101 s), s16 (142 s) and js18 (211 s). s18 not run.

Seconds. First figure: run 1's median (n = 6). Then the p25 and the min over both runs
(n = 11).

| command | backend | js16 | s16 | js18 | s18 |
|---|---|---|---|---|---|
| groth16 setup | cpu | 1.445 / 1.443 / 1.421 | 2.798 / 2.790 / 2.700 | 5.269 / 5.228 / 5.151 | 10.899 / 10.812 / 10.544 |
| | metal | 1.785 / 1.784 / 1.781 | 3.077 / 3.067 / 3.061 | 6.872 / 6.872 / 6.789 | 11.948 / 11.858 / 11.743 |
| zkey contribute | cpu | 0.564 / 0.563 / 0.560 | 0.706 / 0.705 / 0.702 | 2.085 / 2.083 / 2.078 | 2.586 / 2.585 / 2.577 |
| | metal | 0.310 / 0.308 / 0.301 | 0.354 / 0.353 / 0.344 | 0.856 / 0.843 / 0.808 | 1.006 / 1.001 / 0.991 |
| zkey beacon | cpu | 0.465 / 0.464 / 0.464 | 0.576 / 0.575 / 0.573 | 1.737 / 1.724 / 1.708 | 2.146 / 2.122 / 2.120 |
| | metal | 0.377 / 0.377 / 0.376 | 0.396 / 0.395 / 0.393 | 0.779 / 0.764 / 0.752 | 1.038 / 0.977 / 0.963 |
| zkey verify r1cs, exact | cpu | 1.580 / 1.578 / 1.573 | 2.954 / 2.952 / 2.822 | 5.730 / 5.630 / 5.497 | 11.178 / 11.156 / 11.001 |
| | metal | 1.931 / 1.927 / 1.909 | 3.242 / 3.239 / 3.192 | 7.244 / 7.193 / 7.140 | 12.251 / 12.181 / 12.093 |
| zkey verify r1cs, random | cpu | 1.065 / 1.064 / 1.042 | 1.395 / 1.380 / 1.353 | 3.753 / 3.719 / 3.660 | 4.809 / 4.788 / 4.708 |
| | metal | 1.216 / 1.212 / 1.193 | 1.373 / 1.368 / 1.339 | 4.163 / 4.128 / 4.104 | 4.639 / 4.613 / 4.595 |
| all five | cpu | 5.12 | 8.43 | 18.57 | 31.62 |
| | metal | 5.62 | 8.44 | 19.91 | 30.88 |

Metal over CPU, run 1 medians (above 1 is Metal slower):

| command | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| groth16 setup | 1.24 | 1.10 | 1.30 | 1.10 |
| zkey contribute | 0.55 | 0.50 | 0.41 | 0.39 |
| zkey beacon | 0.81 | 0.69 | 0.45 | 0.48 |
| zkey verify r1cs, exact | 1.22 | 1.10 | 1.26 | 1.10 |
| zkey verify r1cs, random | 1.14 | 0.98 | 1.11 | 0.96 |

Metal wins the two key-scale commands 1.2x to 2.6x and loses `groth16 setup` and the exact
check at every size by 10 to 30%. The whole phase 2 is a wash: Metal's five commands take
0.98 to 1.10 of the CPU's.

Run 2's medians, s, cpu then metal: js16 (load 3 to 13) setup 1.728 and 1.818, contribute
0.668 and 0.324, beacon 0.532 and 0.394, exact 1.859 and 2.036, random 1.268 and 1.249;
s16 (10 to 17) 3.354 and 3.181, 0.865 and 0.372, 0.698 and 0.411, 3.553 and 3.339, 1.596
and 1.416; js18 (14 to 149) 7.312 and 7.328, 2.735 and 0.870, 2.254 and 0.842, 7.608 and
7.487, 4.167 and 4.676; s18 (10 to 63) 11.023 and 11.858, 2.624 and 1.021, 2.180 and 0.977,
11.524 and 12.181, 4.829 and 4.616. The CPU moved by up to 39%, Metal by up to 12%, and
the p25 over both runs is run 1's median within 2% everywhere but s18's Metal beacon
(0.977 against 1.038).

Peak RSS, MiB, the larger of the two runs, cpu / metal:

| command | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| groth16 setup | 629 / 660 | 754 / 1,060 | 965 / 1,537 | 1,113 / 2,037 |
| zkey contribute | 108 / 101 | 139 / 131 | 234 / 253 | 326 / 368 |
| zkey beacon | 119 / 156 | 145 / 191 | 247 / 494 | 333 / 577 |
| zkey verify r1cs, exact | 672 / 707 | 822 / 1,118 | 1,169 / 1,616 | 1,416 / 2,238 |
| zkey verify r1cs, random | 350 / 476 | 393 / 526 | 972 / 1,116 | 1,236 / 1,435 |

`zkey export verificationkey` is the x86 note's "under 10 ms" and was left out.

Small keys, for what does not scale (`fixed.sh`, 5 rounds interleaved, load 10 to 12, ms,
medians, setup's and beacon's keys `cmp`-equal across backends): tiny_mul (2 constraints)
setup 10 cpu and 37 metal, contribute 14 and 41, beacon 13 and 39, exact 23 and 49, random
26 and 52; js_1x1_d8 (3,359 constraints, 2^12) setup 378 and 378, contribute 112 and 91,
beacon 95 and 102, exact 404 and 398, random 170 and 227; js_2x2_d16 (10,153, 2^14) setup
577 and 702, contribute 188 and 120, beacon 157 and 246, exact 615 and 749, random 376 and
432.

## Phase 1. Trace, CPU (`bls_ceremony_trace phase2-counts POWER R1CS`)

No timings in this section. The ladders are replayed on the scalars each command hands
them: setup's own coefficients, one random `1/delta` for the key scales. aarch64 runs the
scalar batched affine ladder (`batch::mul_sums_in`) through `compose_tasks`; the IFMA
ladder and `compose_named` of the x86 note are x86 only (`batch::mul_sums_of_shares()` is
false here). A ladder count is affine doublings (`dbl`) and additions (`add`), the
odd-multiple tables (`tdbl`, `tadd`), endomorphism images (`endo`) and shared inversions
(`inv`, one a round of a task). "Model Fq-mul" is the tool's own: G1 `dbl` 4 + 3, `add`
3 + 3, `endo` 1; G2 10 + 7, 8 + 7 and 4; the inversions themselves are not in it. Plans
(windows, chunks, ranges) are as the code makes them for 12 threads.

### groth16 setup, in order

`|` in a row is side by side (`rayon::join`); csHash runs on a thread of its own
throughout.

| # | segment | 2^16 (js16, s16) | 2^18 (js18, s18) | parallel structure |
|---|---|---|---|---|
| 1 | open: r1cs and ptau mapped, header points, header hash of 6 points | | | serial |
| 2 | r1cs walks (count, fill), the coefficient section | 35,405 and 60,000 constraints; 8,191,484 and 18,480,136 B | 140,261 and 240,000; 32,556,572 and 73,920,136 B | serial |
| 2 | beside it, the Lagrange read: Fq range check, then the subgroup check of all 4 blocks | 655,360 coordinates, 31,457,280 B; 3 x 65,536 G1 + 65,536 G2 | 2,621,440 coordinates, 125,829,120 B; 3 x 262,144 G1 + 262,144 G2 | pool |
| | a block's check | on-curve 65,536; c 8, 8 windows, 3 chunks; about 522,240 batched affine bucket inserts; fold 12,288 XYZZ adds; 64 single-point tests | on-curve 262,144; c 11, 6 windows, 4 chunks; about 1,572,096 inserts; fold 98,304 adds; 66 tests | 24 tasks a block |
| 3 | IC compose (section 3) | js16 11 slots: 34 unit terms, 12 ladder terms, one multiexp slot of 13,923 bases (c 12, 11 windows). s16 3 slots: 27 ladder terms, one multiexp slot of 60,001 (c 14, 10 windows) | js18 35 slots: 130 unit, 48 ladder, multiexp 55,179 (c 14, 10 windows). s18 3 slots: 27 ladder, multiexp 240,001 (c 16, 9 windows, 32,768 buckets) | multiexp: windows on the pool, one range |
| 4 | H points: the odd elements of the 2D tauG1 Lagrange block, decoded, written | 65,536; 6,291,456 B | 262,144; 25,165,824 B | |
| 5 | H hash: 2 decodes from section 2, affine differences (an inversion a task of 1,024), uncompressed encode, csHash | 4 chunks of 16,384; 6,291,456 B hashed | 16 chunks; 25,165,824 B hashed | pool, csHash beside |
| 6 to 9 | C (section 8), A (5), B1 (6), B2 (7, G2) compose | table below | table below | tasks of 4,096 ladder terms on the pool, at most 16 terms a sum; a chunk of 2^18 slots composed while the one before is emitted |
| 10 | normalise, LEM encode, write; csHash of 3, 5 to 8 | hashed 23,354,496 (js16) and 35,094,336 B (s16) with the H hash's | 92,761,344 (js18) and 140,368,704 B (s18) | csHash serial on its thread |
| 11 | stage fsync (plain `fsync(2)`), rename, directory fsync | 31.5 and 53.6 MB | 125.3 and 214.3 MB | serial, I/O |

Compose, per section. `unit` terms are one XYZZ mixed addition each.

| input | section | slots | unit terms | ladder terms | sums | tasks | dbl | add | tdbl | tadd | endo | inv | model Fq-mul, M | multiexp slot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| js16 | C | 35,537 | 87,177 | 370,525 | 28,998 | 112 | 3,688,858 | 16,012,754 | 370,525 | 2,592,590 | 2,963,115 | 193,975 | 143.0 | |
| js16 | A | 35,548 | 32,134 | 41,118 | 12,317 | 18 | 1,552,975 | 1,756,777 | 41,118 | 287,802 | 328,920 | 15,410 | 23.8 | 1,381 bases, c 9, 15 windows |
| js16 | B1 | 35,548 | 28,339 | 81,718 | 13,309 | 27 | 1,677,664 | 3,524,683 | 81,718 | 571,916 | 653,634 | 34,619 | 37.5 | 1,480, c 9, 15 |
| js16 | B2 | 35,548 | 28,339 | 81,718 | 13,309 | 27 | 843,959 | 3,580,952 | 81,718 | 571,076 | 1,958,382 | 26,835 | 85.9 | 1,480, c 9, 15 |
| s16 | C | 60,003 | 60,000 | 359,973 | 59,872 | 103 | 7,624,518 | 15,562,613 | 359,973 | 2,518,516 | 2,878,489 | 123,575 | 167.3 | |
| s16 | A | 60,006 | 2 | 180,000 | 57,221 | 44 | 7,261,869 | 7,755,092 | 180,000 | 1,259,361 | 1,439,361 | 41,876 | 107.6 | 60,001, c 14, 10 |
| s16 | B1 | 60,006 | 0 | 180,000 | 57,151 | 44 | 7,253,228 | 7,754,202 | 180,000 | 1,259,344 | 1,439,344 | 41,980 | 107.6 | |
| s16 | B2 | 60,006 | 0 | 180,000 | 57,151 | 44 | 3,629,542 | 7,913,735 | 180,000 | 1,259,266 | 4,317,798 | 32,585 | 219.6 | |
| js18 | C | 140,789 | 345,309 | 1,469,197 | 114,966 | 441 | 14,624,578 | 63,492,206 | 1,469,197 | 10,280,114 | 11,749,311 | 765,392 | 567.0 | |
| js18 | A | 140,824 | 127,282 | 163,710 | 48,833 | 71 | 6,156,883 | 6,994,333 | 163,710 | 1,145,874 | 1,309,584 | 56,908 | 94.4 | 5,497, c 11, 12 |
| js18 | B1 | 140,824 | 112,219 | 325,342 | 52,801 | 107 | 6,655,732 | 14,032,615 | 325,342 | 2,276,996 | 2,602,338 | 133,023 | 149.3 | 5,872, c 11, 12 |
| js18 | B2 | 140,824 | 112,219 | 325,342 | 52,801 | 107 | 3,348,383 | 14,256,680 | 325,342 | 2,273,588 | 7,796,790 | 102,906 | 341.6 | 5,872, c 11, 12 |
| s18 | C | 240,003 | 240,000 | 1,439,973 | 239,561 | 410 | 30,507,255 | 62,255,745 | 1,439,973 | 10,074,403 | 11,514,376 | 491,976 | 669.1 | |
| s18 | A | 240,006 | 2 | 720,000 | 229,075 | 176 | 29,071,947 | 31,018,800 | 720,000 | 5,037,276 | 5,757,276 | 167,909 | 430.6 | 240,001, c 16, 9 |
| s18 | B1 | 240,006 | 0 | 720,000 | 228,970 | 176 | 29,058,690 | 31,019,636 | 720,000 | 5,037,316 | 5,757,316 | 168,144 | 430.5 | |
| s18 | B2 | 240,006 | 0 | 720,000 | 228,970 | 176 | 14,540,996 | 31,658,048 | 720,000 | 5,037,096 | 17,271,288 | 130,952 | 878.9 | |

A sum's terms share its doublings, so the doublings a term fall with the terms a sum: js18's
C has 12.8 terms a sum and 10 doublings a term, s18's C 6.0 and 21, s18's A 3.1 and 40.
Additions are 43 to 44 a term everywhere, tables 1 `tdbl` + 7 `tadd` and 8 `endo` (24 in
G2). A task's
rounds (`inv` over tasks) are 1,200 on s18's C and 954 on its A, 1,736 on js18's C: the
longest sum of a task sets them, as on x86.

### zkey contribute and zkey beacon

| segment | js16 | s16 | js18 | s18 | parallel structure |
|---|---|---|---|---|---|
| header: delta times the key (ark), the key's 3 G1 + 1 G2 products, hash to G2, `1/delta` | | | | | serial |
| copy sections 3 to 7 verbatim, B | 21,844,140 | 41,523,896 | 86,637,516 | 166,083,896 | serial, page cache |
| sections 8 (L) and 9 (H), G1 points | 35,537 + 65,536 | 60,003 + 65,536 | 140,789 + 262,144 | 240,003 + 262,144 | a call a 2^18 chunk: one each |
| per chunk: decode (Fq range check), subgroup check, key scale, LEM encode, write; B in and out | 9,703,008 | 12,051,744 | 38,681,568 | 48,206,112 | the write of chunk `i` beside the scale of chunk `i+1` |
| the chunk's subgroup check | c 8, 8 windows, 3 chunks | the same | c 11, 6 windows, 4 chunks | the same | 24 tasks |
| contribute: constant-time key scale (`batch::scale_secret_in`) | 99 batches, 20,097 rounds, 12,937,344 dbl, 6,771,891 add, 6,670,818 lookups | 123, 24,969, 16,068,992, 8,411,113, 8,285,574 | 394, 79,982, 51,575,424, 26,996,511, 26,593,578 | 491, 99,673, 64,274,816, 33,643,849, 33,141,702 | 1,024 ladders a task |
| beacon: public key scale (`mul_sums_in`, one term a sum) | 12,836,271 dbl, 4,143,993 add, 707,511 tadd, 808,584 endo, 17,424 inv, 120.5 M model Fq-mul | 15,943,453, 5,147,099, 878,773, 1,004,312, 21,648, 149.6 M | 51,172,491, 16,520,253, 2,820,531, 3,223,464, 69,344, 480.3 M | 63,772,669, 20,588,027, 3,515,029, 4,017,176, 86,416, 598.6 M | 1,024 sums a task |
| stage fsync, rename | 31.5 MB | 53.6 MB | 125.3 MB | 214.3 MB | serial, I/O |

A ladder: constant time 128 doublings + 67 complete additions + 66 lookups (a masked scan
of 8 rows each) in 203 rounds a batch of 1,024, whatever the scalar; public 127 doublings +
41 additions, a table of 1 + 7 (the `tdbl`, one a point, is left out of the row above) and
8 endomorphism images, 176 rounds a batch, about 1,192 model Fq-mul a point.

### zkey verify r1cs

| segment | exact | random | notes |
|---|---|---|---|
| setup 1 to 3 and 5 | as setup: coefficient bytes and IC compared, no H section, no write | the same | |
| C compose, then the L check a 2^18 chunk | decode the final key's chunk, subgroup check of it, 2 multiexps of 32-bit scalars (init and final): n_vars - n_public - 1 bases each; c 13, 3 windows, 1 range at 2^16; c 11, 3 windows, 8 ranges at 2^18 | the same | the multiexps check nothing: every scalar is below lambda |
| A, B1, B2 | composed as setup, LEM encoded, compared; csHash | `lagrange_scalars` (an r1cs walk) beside the reduction of the final key's A, B1 (n_vars G1 each) and B2 (n_vars G2): decode, on-curve, subgroup check, multiexp of 128-bit scalars (1.33 entries a base; c 13 at js16, 14 at s16, 15 at js18, 16 at s18), uncompressed encode, csHash. Then 3 full-width multiexps over the Lagrange blocks (A and B1 over tauG1, B2 over tauG2): 2 entries a base, c 15, 9 windows, 1 range at 2^16; c 13, 10 windows, 3 ranges at 2^18 | no second subgroup check anywhere: the x86 note's repeats are gone from this source |
| L pairing check | 2 pairings | the same | |
| H check | D random scalars below lambda; decode 2 x (D - 1) G1 of section 2; D - 1 batched affine differences; on-curve; multiexp with no subgroup check (1 entry a base; c 13, 10 windows at 2^16; c 16, 8 windows at 2^18); coset shift (D Fr mul) and Fr NTT 2^p (`ntt::bls12_381::coset_ntt`); decode section 9, subgroup check, full-width multiexp (as the Lagrange ones); 2 pairings | the same | |

Subgroup checks a command, each point once: setup 3 D G1 + D G2. contribute and beacon L +
D G1 (101,073, 125,539, 402,933, 502,147). exact: setup's, plus the final key's L and H:
297,681 G1 + 65,536 G2 (js16), 322,147 + 65,536 (s16), 1,189,365 + 262,144 (js18),
1,288,579 + 262,144 (s18). random adds the final key's A, B1 and B2: 368,777 + 101,084,
442,159 + 125,542, 1,471,013 + 402,968, 1,768,591 + 502,150.

## Phase 1. Trace, Metal (`bls_cer_phase2 counts R1CS PTAU`)

No timings in this section. `--backend metal` moves three things to `BlsMetalCeremony`:
setup's composes (so also both verifies' recomputation), the public key scale and the
secret one. Everything else in the tables above runs on the CPU as it does there: the
Lagrange read and every subgroup check, the H hash, csHash, the L and H checks, the random
check's reductions, all decode, encode and I/O. `zkey verify` hands the engine only what it
recomputes (`setup_msm`); the checks of the final key stay on the CPU engine (`check_msm`).

Compose on the device:

- A term of coefficient 1 or -1 is an XYZZ mixed addition on the host's pool, as on the
  CPU. A call of fewer than 256 terms, a multiexp of fewer than 256 bases and a key scale
  of fewer than 256 points stay on the CPU.
- The ladder terms are gathered 2^18 or more at a time and each batch is one `mul_sums`
  call. The call's first sums, 200 permille of its terms in G1 and 350 in G2, go to the
  CPU's ladders (batches of 4,096 terms on the pool). The rest are products on the device,
  one a thread: G1 a table of 7 XYZZ adds, 132 doublings and at most 66 adds (33 windows of
  4 bits over two 128-bit halves); G2 7, 68 and at most 68 (17 windows over four base-z
  digits). The device does not share a sum's doublings.
- A command buffer holds at most 8,192 G1 products or 4,096 G2 ones, one dispatch and one
  seal. The buffers of a call (a slab is 2^20 points) are committed back to back and waited
  for once: one sync point a call.
- Up 96 B of affine point and 32 B of split scalar a G1 product (192 + 32 in G2), down 192
  B of XYZZ (384). On the host after: one XYZZ add a product into its sum, one inversion a
  1,024 sums.
- A multiexp slot goes to the device's Pippenger (the prover's kernels): command buffers
  `digits`, `accumulate` (one or more), `merge`, `reduce`, one submission.

| input | section | `mul_sums` calls | CPU share, terms | device products | command buffers | bytes up | bytes down | multiexp on the device |
|---|---|---|---|---|---|---|---|---|
| js16 | IC | 0 | | | | | | 13,923 bases, 255-bit |
| js16 | C | 2 | 74,093 | 296,432 | 37 | 37,943,296 | 56,914,944 | |
| js16 | A | 1 | 8,215 | 32,903 | 5 | 4,211,584 | 6,317,376 | 1,381 |
| js16 | B1 | 1 | 16,338 | 65,380 | 8 | 8,368,640 | 12,552,960 | 1,480 |
| js16 | B2 | 1 | 28,598 | 53,120 | 13 | 11,898,880 | 20,398,080 | 1,480 |
| s16 | IC | 0 | | | | | | 60,001 |
| s16 | C | 2 | 71,990 | 287,983 | 36 | 36,861,824 | 55,292,736 | |
| s16 | A | 1 | 35,999 | 144,001 | 18 | 18,432,128 | 27,648,192 | 60,001 |
| s16 | B1 | 1 | 35,999 | 144,001 | 18 | 18,432,128 | 27,648,192 | |
| s16 | B2 | 1 | 63,000 | 117,000 | 29 | 26,208,000 | 44,928,000 | |
| js18 | IC | 0 | | | | | | 55,179 |
| js18 | C | 7 | 293,756 | 1,175,441 | 147 | 150,456,448 | 225,684,672 | |
| js18 | A | 2 | 32,724 | 130,986 | 17 | 16,766,208 | 25,149,312 | 5,497 |
| js18 | B1 | 2 | 65,054 | 260,288 | 33 | 33,316,864 | 49,975,296 | 5,872 |
| js18 | B2 | 2 | 113,864 | 211,478 | 53 | 47,371,072 | 81,207,552 | 5,872 |
| s18 | IC | 0 | | | | | | 240,001 |
| s18 | C | 7 | 287,974 | 1,151,999 | 141 | 147,455,872 | 221,183,808 | |
| s18 | A | 3 | 143,998 | 576,002 | 72 | 73,728,256 | 110,592,384 | 240,001 |
| s18 | B1 | 3 | 143,997 | 576,003 | 72 | 73,728,384 | 110,592,576 | |
| s18 | B2 | 3 | 251,996 | 468,004 | 116 | 104,832,896 | 179,713,536 | |

The measured buffer counts (Phase 3) are these plus 4 or 5 a multiexp (8 on s18's
240,001 bases).

Key scales on the device, sections 8 and 9, one call a 2^18 chunk (two calls a command at
these sizes):

| | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| beacon, public: CPU share, points (200 permille, batches of 4,096 on the pool) | 20,214 | 25,107 | 80,585 | 100,428 |
| beacon: device products | 80,859 | 100,432 | 322,348 | 401,719 |
| beacon: command buffers of at most 8,192, in 2 submissions | 11 | 13 | 40 | 50 |
| beacon: bytes up (96 + 32 a product) / down (192) | 10,349,952 / 15,524,928 | 12,855,296 / 19,282,944 | 41,260,544 / 61,890,816 | 51,420,032 / 77,130,048 |
| contribute, secret: buffers if all on the device (8,192 threads each) | 5 + 8 | 8 + 8 | 18 + 32 | 30 + 32 |

The secret key scale is constant time on both sides. A product is a thread: a table of 8
complete adds, 128 doublings and 67 complete adds, every table read a masked scan of 8
rows, in one dispatch (G2: two dispatches in two command buffers). A command buffer is
8,192 threads in either group, a piece 4 buffers (32,768 points), and two host threads keep
a piece each on the device. The CPU's constant-time ladders take batches of 64 to 256 from
the front of a call while the device takes pieces from the back until they meet, so the
split follows the two clocks (200 permille to the CPU before either has finished anything)
and is measured, not counted: Phase 3 has it. Up 128 B a point, down 288 B (X : Y : Z);
each readback is checked reduced and on the curve and three of its points against the
CPU's ladder.

Command buffers a command, measured (`gpu.sh`, three runs each):

| command | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| groth16 setup and verify exact | 79 | 111 | 268 | 417 |
| of which `mul_sums` calls (sync points) | 5 | 5 | 13 | 16 |
| zkey contribute | 11 | 13 | 34 or 35 | 43 or 44 |
| zkey beacon | 11 | 13 | 40 | 50 |
| zkey verify random | 59 | 64 | 189 | 204 |

In the random check the device takes the IC multiexp, C's compose and the three full-width
multiexps over the Lagrange blocks (4 `digits` buffers, 10 to 51 `accumulate`).

## Intrinsics phase 2 adds

The proving note has Fq, Fr, Fq2, the point operations, the fills, memory and the GPU's
field and point rates. Added here:

The ladders alone (`bls_ladder`, a batch of 1,024 on one thread and a batch a thread over
the pool, sixteen sums and the last of each kind held to ark's before timing; three passes
at load 11 to 14), us a ladder:

| ladder | one thread | 8 threads, wall | 12 threads, wall |
|---|---|---|---|
| G1 public (`mul_sums_in`) | 35.9 to 36.8 | 4.70 to 4.72 | 4.42 to 4.45 |
| G1 constant time (`mul_batch_secret_in`) | 43.7 to 44.5 | 5.76 to 5.81 | 5.24 to 5.29 |
| G1 constant time, batch 256 | 45.6 to 45.9 | | 5.55 |
| G2 public | 62.0 to 64.4 | 8.61 to 8.83 | 7.57 to 7.68 |
| G2 constant time | 79.0 to 81.7 | 10.92 to 10.97 | 9.93 to 10.15 |
| G2 constant time, batch 256 | 80.8 to 81.8 | | 9.91 to 9.97 |

The pool is 8.2 to 8.4x one thread on three of them and 7.9x on the G2 constant-time one;
12 threads are 6 to 14% ahead of 8. Constant time costs 1.21x the public ladder in G1 and
1.26x in G2 on one thread. Phase 2's key scales are G1 only (the G2 rows are phase 1's).

Subgroup check alone (`bls_ceremony_trace subgroup`, prefixes of the tauG1 and tauG2
Lagrange blocks, every run asserting no point outside; load 17), ns a point:

| points | G1, 12 threads | G1, 8 | G1, 1 | G2, 12 threads | G2, 8 | G2, 1 |
|---|---|---|---|---|---|---|
| 2^12 | 884 | 581 | 3,016 | 1,512 | 1,493 | 6,876 |
| 2^14 | 565 | 398 | 2,175 | 813 | 783 | 5,338 |
| 2^16 | 272 | 272 | 1,494 | 658 | 662 | 4,033 |
| 2^18 | 193 | 244 | | 534 | 660 | |

At 2^16 the pool is 5.5x one thread in G1 and 6.1x in G2, and 12 threads are no faster
than 8.

BLAKE2b and Fr (`bls_ceremony_trace intrinsics 18` and `16`, median of 7, three runs at
load 4, spread under 1.5% on the one-thread rows):

| | figure |
|---|---|
| BLAKE2b-512 through `Transcript` (csHash), 1 MiB updates, one thread | 1.00 to 1.02 GB/s |
| BLAKE2b-512, `blake2` crate, one call, one thread | 1.10 to 1.13 GB/s |
| Fr batch inversion (`ark_ff::batch_inversion`), one batch of 2^18 or 2^16, one thread | 50.9 to 51.9 ns an element |
| the same in batches of 1,024, one thread | 53.7 to 55.5 |
| the same in batches of 1,024 on the pool | 6.8 to 7.0 (2^18), 7.7 to 9.0 (2^16), wall |
| one Fr inversion (ark-ff) | 3.32 to 3.37 us |

Phase 2 itself has no Fr batch inversion on its path: its batched inversions are Fq and
Fq2 (the proving note: 84.5 and 234 ns an element on one thread). csHash in the probe
agrees with the first row: 67.6 MB in 67.4 ms on js18, 115.2 MB in 113.3 ms on s18.

Output write and fsync (`fsync.py`, the scratch volume, median of 5, two runs, load 16):

| file | write to the page cache | `fsync(2)` | `F_FULLFSYNC` | rename |
|---|---|---|---|---|
| 30 MiB | 3.3 ms (8.8 GiB/s) | 1.6 ms | 8.1 to 8.2 ms | 0.12 ms |
| 51 MiB | 6.2 ms (8.0) | 1.3 to 1.4 | 8.1 to 8.8 | 0.12 |
| 120 MiB | 14.9 to 22.3 ms (5.3 to 7.9) | 1.6 to 1.8 | 12.3 to 47.3 | 0.13 to 0.21 |
| 204 MiB | 25.9 to 26.1 ms (7.6 to 7.7) | 1.4 | 16.7 to 20.9 | 0.15 to 0.16 |

`formats::stage` calls plain `fsync(2)`, which on macOS does not flush the drive cache and
returns in under 2 ms whatever the size. `F_FULLFSYNC` is not what the code calls. So the
x86 note's third-largest segment (2.3 s on its 429 MB key) is not a segment here.

On the device, from GPU time, all checked against the CPU's result:

| kernel | threads a buffer | GPU ms a buffer | us a product | k products/s |
|---|---|---|---|---|
| G1 product, compose (`mul_sums`) | 8,192 | 17.0 to 17.4 | 2.10 to 2.14 | 467 to 475 |
| G2 product, compose | 4,096 | 46.4 to 48.9 | 11.65 to 11.82 | 85 to 86 |
| G1 public key scale | 8,192 | 14.0 to 15.0 | 1.72 to 1.86 | 536 to 582 |
| G1 secret key scale | 8,192 | 18.2 to 19.2 | 2.23 to 2.29 | 437 to 448 |
| G2 secret key scale (phase 1's tauG2, 2^15 points) | 8,192, two buffers a product | 24.1 to 25.0 each | 6.03 | 166 |

A buffer in a while runs long: up to 29 ms for a G1 compose buffer, 54.6 for a G2 one,
25.7 for a secret one, and the first buffer of a secret call 26.7 to 30.5.

The G2 secret row is not on phase 2's path (its key scales are G1 only). It comes from a
2^15 `powersoftau contribute` with pinned entropy (`bls_secret_steps contribute`), Metal's
file `cmp`-equal to the CPU's, 3 of 3 with the CPU share and 3 of 3 with it off; the
contribution takes 1.12 to 1.15 s on the CPU and 0.50 to 0.56 on Metal. Whole-engine rates
from `snarkrs-metal`'s `throughput` test (results asserted equal to the CPU's, load 9):
public key scale 2^17 G1 559 to 562 k/s against the CPU's 229 (222 on the first, cold
round), 2^15 G2 113 to 116 k/s against 109.

Launches: a Metal command pays about 26 ms once for the engine (tiny_mul: each of the five
commands is 25 to 28 ms slower on Metal, setup 37 ms against 10). The proving note has the
per-buffer and per-dispatch costs.

## Phase 3. Segments, CPU

`bls_ceremony_trace phase2 POWER DIR R1CS REPS` on the files a round leaves: each segment
alone over the 12-thread pool, a median of 5 (power 16) or 3 (power 18) after a warm-up.
Five passes (six on js16), load 2 to 36. The last pass ran the probe with its checks: the
five composed sections equal to `c0.zkey`'s, the secret key scale equal to the public one
on the same scalar, every multiexp equal to arkworks', all passing; the four or five before
it ran the same code without them and agree with it within the spread. The compose and
key-scale rows are also measured, interleaved and checked against Metal's points, in the
next section's `cpu` column. The figure is the median of the pass medians, then the
smallest pass median. ms.

### groth16 setup

| segment | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| open r1cs and ptau | 0.2 | 0.2 | 0.2 | 0.2 |
| r1cs walks (beside the Lagrange read) | 3.1 / 3.0 | 3.8 / 3.7 | 12.4 / 12.3 | 15.6 / 15.2 |
| Lagrange read | 99.0 / 96.0 | 98.0 / 95.6 | 280.4 / 274.6 | 285.8 / 270.5 |
| for scale: decode of the 4 blocks | 0.6 | 0.6 | 2.7 | 2.7 |
| for scale: subgroup check, one G1 block | 17.6 | 17.5 | 49.7 | 49.6 |
| for scale: subgroup check, the G2 block | 43.0 | 43.3 | 130.0 | 133.0 |
| IC compose | 15.9 / 15.4 | 43.7 / 43.0 | 53.2 / 52.1 | 151.4 / 148.6 |
| H points | 0.5 | 0.5 | 1.6 | 1.6 |
| H hash | 8.9 / 8.7 | 9.1 / 8.9 | 35.5 / 33.8 | 34.8 / 34.1 |
| C compose | 599.0 / 583.8 | 672.1 / 661.3 | 2,350.5 / 2,292.7 | 2,671.4 / 2,587.3 |
| A compose | 108.8 / 104.9 | 515.6 / 511.5 | 383.9 / 369.4 | 1,832.7 / 1,750.0 |
| B1 compose | 169.3 / 166.9 | 435.5 / 420.0 | 610.0 / 600.5 | 1,679.6 / 1,636.5 |
| B2 compose (G2) | 415.8 / 400.7 | 922.5 / 910.2 | 1,500.9 / 1,431.8 | 3,562.9 / 3,517.5 |
| LEM encode of 3, 5 to 8 | 0.6 | 1.0 | 1.4 | 2.4 |
| write the key to the page cache (upper bound) | 4.7 | 7.5 | 16.4 | 28.0 |
| sum (walks under the read) | 1,422 | 2,706 | 5,234 | 10,251 |
| CLI, run 1 median | 1,445 | 2,798 | 5,269 | 10,899 |
| rest | 23 | 92 | 35 | 648 |
| beside, not on the path: csHash input encode | 1.5 | 3.0 | 4.5 | 9.4 |
| beside: csHash over 3, 5 to 8, serial | 16.9 | 28.6 | 68.3 | 113.4 |

The same segments as the CLI's own `-v` stages (0.1 s resolution, medians of 13 runs), s18:
constraints 0.3, IC 0.2, C 2.6, A 2.5, B1 1.6 to 1.7, B2 3.6. js18: 0.3, 0.1, 2.4, 0.4,
0.6, 1.5. s16: 0.1, 0.0, 0.7, 0.6, 0.4, 0.9 to 1.0.

Per unit, wall over the 12-thread pool:

| | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| C, us a ladder term | 1.62 | 1.87 | 1.60 | 1.86 |
| A, us a ladder term (its multiexp slot and unit terms in the time) | 2.65 | 2.86 | 2.35 | 2.55 |
| B1, us a ladder term | 2.07 | 2.42 | 1.87 | 2.33 |
| B2, us a G2 ladder term | 5.09 | 5.12 | 4.61 | 4.95 |
| C, ns a model Fq-mul | 4.19 | 4.02 | 4.15 | 3.99 |
| B1, ns a model Fq-mul | 4.51 | 4.05 | 4.09 | 3.90 |
| B2, ns a model Fq-mul | 4.84 | 4.20 | 4.39 | 4.05 |

The proving note's saturated raw Fq multiply is 3.30 ns (8 threads) to 3.64 (12). By the
model's count the composes run at 3.9 to 4.8 ns a multiply with their inversions, tables,
gathers and unit additions in the time. A G2 ladder term costs 2.1 to 2.5x a G1 one.

### zkey contribute and zkey beacon

| segment | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| decode | 0.2 | 0.3 | 0.8 | 1.0 |
| subgroup check, 8 and 9 | 27.9 / 27.7 | 34.5 / 33.6 | 80.2 / 78.3 | 95.6 / 93.8 |
| key scale, constant time (contribute) | 513.6 / 509.1 | 653.2 / 631.1 | 1,995.1 / 1,964.7 | 2,469.1 / 2,445.8 |
| key scale, public (beacon) | 416.1 / 407.4 | 522.0 / 511.5 | 1,620.4 / 1,595.7 | 2,032.1 / 1,967.6 |
| LEM encode | 0.3 | 0.3 | 0.9 | 1.0 |
| contribute: sum, CLI, rest | 542 / 564 / 22 | 688 / 706 / 18 | 2,077 / 2,085 / 8 | 2,567 / 2,586 / 19 |
| beacon: sum, CLI, rest | 445 / 465 / 20 | 557 / 576 / 19 | 1,702 / 1,737 / 35 | 2,130 / 2,146 / 16 |

Per point over the pool: constant time 4.92 to 5.20 us, public 4.02 to 4.16 us, 1.2x. Per
lane operation (195 a ladder) the constant-time one is 25.2 to 26.7 ns; per model Fq-mul the
public one is 3.37 to 3.49 ns, the bare saturated multiplier. The rest, which holds process
start, the header, the verbatim copy of 22 to 166 MB, the write and the fsync, is 8 to 35
ms: the command is its key scale.

### zkey verify r1cs, beyond setup's segments

| segment | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| L check: decode the final key's section 8 | 0.1 | 0.1 | 0.3 | 0.5 |
| L check: subgroup check of section 8 | 10.2 | 16.3 | 29.2 | 48.5 |
| L check: 2 multiexps of 32-bit scalars | 19.4 | 30.0 | 28.5 | 45.6 |
| H check: decode 2 x (D - 1) of section 2 | 0.3 | 0.3 | 1.0 | 1.0 |
| H check: differences (affine, batched) | 1.8 | 1.9 | 6.9 | 6.8 |
| H check: on-curve pass | 0.8 | 0.8 | 3.1 | 3.1 |
| H check: multiexp of scalars below lambda | 23.3 | 23.1 | 76.6 | 79.9 |
| H check: coset shift and Fr NTT | 3.2 | 3.1 | 7.9 | 7.9 |
| H check: decode section 9 | 0.1 | 0.1 | 0.5 | 0.5 |
| H check: subgroup check of section 9 | 17.6 | 17.5 | 50.3 | 49.0 |
| H check: full-width multiexp over section 9 | 44.6 | 44.2 | 136.3 | 143.3 |
| H check, sum | 91.7 | 91.0 | 282.6 | 291.5 |
| random: 2 full-width multiexps over the tauG1 block | 90.1 | 88.4 | 286.8 | 292.0 |
| random: full-width multiexp over the tauG2 block | 121.9 | 122.8 | 399.4 | 391.3 |
| random: reduce A (decode + on-curve, subgroup check, multiexp, encode) | 0.6, 10.1, 16.1, 0.3 | 1.0, 15.5, 25.6, 0.5 | 2.1, 28.9, 55.8, 1.1 | 3.3, 44.3, 91.0, 1.6 |
| random: reduce B1 | 0.4, 7.4, 10.8, 0.2 | 1.0, 15.7, 25.6, 0.5 | 1.4, 21.8, 40.0, 0.8 | 3.1, 43.5, 90.6, 1.8 |
| random: reduce B2 (G2) | 1.0, 17.9, 28.7, 0.4 | 2.5, 39.5, 71.5, 0.9 | 3.7, 56.8, 107.0, 1.4 | 8.6, 114.4, 272.5, 3.3 |
| random: combine + reduce, each alone, sum | 306 | 411 | 1,007 | 1,361 |
| random: the command's "A, B1, B2 combined" stage | 200 | 400 | 600 | 1,300 |

The pairings (4 a verify) are not timed.

### Additivity, CPU

| command | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| setup: segments / CLI | 1,422 / 1,445 | 2,706 / 2,798 | 5,234 / 5,269 | 10,251 / 10,899 |
| contribute: segments / CLI | 542 / 564 | 688 / 706 | 2,077 / 2,085 | 2,567 / 2,586 |
| beacon: segments / CLI | 445 / 465 | 557 / 576 | 1,702 / 1,737 | 2,130 / 2,146 |
| exact: the read, H hash and the five composes, + L check + H check / CLI | 1,538 / 1,580 | 2,834 / 2,954 | 5,555 / 5,730 | 10,605 / 11,178 |
| random: read, IC, H hash, C, L check, H check, combine and reduce alone / CLI | 1,150 / 1,065 | 1,371 / 1,395 | 4,067 / 3,753 | 4,891 / 4,809 |
| random: the same with the command's own combined stage / CLI | 1,044 / 1,065 | 1,360 / 1,395 | 3,660 / 3,753 | 4,830 / 4,809 |

Everything adds to 94 to 100% of its command except two things:

- **A compose is slower in the command than alone, on s18 only.** The CLI's A stage is 2.5
  s (13 runs, 1.9 to 2.6) against 1.83 s alone (5 passes, 1.75 to 1.93), and that 0.65 s is
  the whole of setup's 648 ms rest and of the exact check's 573. C, B1 and B2 match their
  stages, s16's A matches (0.5 to 0.7 against 0.516), and Metal's A does too (1.4 to 1.6 in
  the command, 1.60 alone). Not explained. The crashed run left one `sample` of the command
  over 1.27 s that overlaps the A stage: the pool's 12 threads are in `__psynch_cvwait` for
  42% of their samples and in the ladder for the rest, the main thread waits in
  `point_section`'s `rayon::join` throughout, and no multiexp frame appears. One sample, at
  load 11 to 18; the stage figures are the evidence, the sample a hint.
- **The random check's combine and reduce overlap** on the js circuits (side by side in the
  command): 306 ms alone against 0.2 s in the command on js16, 1,007 against 0.6 on js18.
  Neither half fills 12 threads alone there. On the synthetic circuits they add (411 and
  0.4, 1,361 and 1.3).

## Phase 3. Segments, Metal

`bls_cer_phase2 segments R1CS PTAU c0.zkey REPS`: in a child process, each segment `REPS`
times (5 at power 16, 3 at 18), the CPU engine's run and Metal's back to back in every
repeat, Metal's points asserted equal to the CPU's every time. GPU time is the sum of the
segment's command buffers' `GPUEndTime - GPUStartTime` (`G16_METAL_CB_TIMES=1`); one queue
runs them one after another, so the sum is the device's busy time. Three passes, load 5 to
42; medians of the pass medians. No submission was retried in any pass ("Impacting
Interactivity" did not occur in a command or a segment run).

ms. `cpu` is the CPU engine in the same process, `wall` Metal's host wall, `gpu` the GPU
sum, then the command buffers.

| segment | js16: cpu / wall / gpu / buffers | s16 | js18 | s18 |
|---|---|---|---|---|
| IC compose (a multiexp) | 16.0 / 12.3 / 8.5 / 4 | 46.8 / 30.6 / 21.1 / 5 | 53.2 / 36.1 / 24.1 / 5 | 153.6 / 93.9 / 61.2 / 8 |
| C compose | 594.4 / 686.3 / 626.8 / 37 | 672.6 / 662.0 / 610.2 / 36 | 2,301.5 / 2,744.4 / 2,489.3 / 147 | 2,622.3 / 2,747.3 / 2,422.9 / 141 |
| A compose | 113.7 / 93.2 / 83.3 / 9 | 514.1 / 367.1 / 327.6 / 23 | 380.8 / 329.9 / 289.0 / 21 | 1,863.8 / 1,604.9 / 1,289.5 / 80 |
| B1 compose | 173.1 / 152.0 / 138.3 / 12 | 428.8 / 336.9 / 306.1 / 18 | 593.2 / 619.7 / 555.3 / 37 | 1,668.2 / 1,392.3 / 1,232.6 / 72 |
| B2 compose (G2) | 396.0 / 645.3 / 618.8 / 17 | 910.8 / 1,445.3 / 1,376.1 / 29 | 1,465.6 / 2,615.1 / 2,475.8 / 58 | 3,554.1 / 5,829.9 / 5,532.9 / 116 |
| public key scale, section 8 | 151.8 / 147.5 / 53.0 / 4 | 255.9 / 155.9 / 84.5 / 6 | 572.0 / 208.4 / 193.9 / 14 | 967.2 / 367.0 / 330.3 / 24 |
| public key scale, section 9 | 268.5 / 156.0 / 94.7 / 7 | 274.4 / 158.5 / 94.7 / 7 | 1,067.2 / 389.9 / 361.1 / 26 | 1,045.1 / 413.7 / 360.6 / 26 |
| secret key scale, section 8 | 187.5 / 89.5 / 73.2 / 4 | 312.1 / 119.2 / 110.2 / 6 | 699.3 / 236.3 / 221.2 / 12 | 1,179.2 / 399.0 / 368.7 / 20 |
| secret key scale, section 9 | 327.5 / 145.5 / 128.1 / 7 | 340.9 / 138.2 / 128.5 / 7 | 1,290.3 / 432.0 / 412.7 / 22 | 1,293.2 / 445.9 / 411.1 / 22 |

Metal's wall over the CPU's (above 1 is Metal slower):

| segment | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| IC compose | 0.77 | 0.65 | 0.68 | 0.61 |
| C compose | 1.15 | 0.98 | 1.19 | 1.05 |
| A compose | 0.82 | 0.71 | 0.87 | 0.86 |
| B1 compose | 0.88 | 0.79 | 1.04 | 0.83 |
| B2 compose (G2) | 1.63 | 1.59 | 1.78 | 1.64 |
| public key scale, 8 and 9 | 0.97, 0.58 | 0.61, 0.58 | 0.36, 0.37 | 0.38, 0.40 |
| secret key scale, 8 and 9 | 0.48, 0.44 | 0.38, 0.41 | 0.34, 0.33 | 0.34, 0.34 |

The device is busy for 80 to 96% of the wall of C, A, B1 and B2 (65 to 69% of the IC
multiexp's) and 87 to 96% of a key scale's at 2^18: these segments are the GPU's time, not
the host's. The secret key scale's measured
split, points to the CPU of the call's: section 8 2,769 of 35,537 (js16), 10,851 of 60,003
(s16), 42,485 of 140,789 (js18), 76,163 of 240,003 (s18, 67,971 to 79,534 in the command);
section 9 8,192 of 65,536 and 81,920 of 262,144 (73,728 to 81,920). At 2^18 the CPU's last
batch and the device's last buffer end within 10 ms of each other (424 and 422 ms, 394 and
386); at 2^16 the CPU is done at about 17 to 61 ms and the device at 76 to 152.

With the public CPU share off (`G16_BLS_METAL_CPU_SHARE_G1=0 G16_BLS_METAL_CPU_SHARE_G2=0`,
one pass of 3 repeats, load 15, results still equal to the CPU's), wall and GPU ms, js16
then js18: C 862.9 and 790.3 (47 buffers), 3,310.8 and 3,104.5 (183); A 114.9, 398.5; B1
206.3, 742.2; B2 975.4 and 939.5 (24), 3,887.2 and 3,728.2 (85); public key scale of
section 8 71.5 and 67.1, 268.6 and 247.6; of section 9 117.5 and 111.9, 464.4 and 443.6.

Products a command buffer of the public kernels (`G16_BLS_CER_BUDGET`, shipped at 8,192
G1 products, a G2 one counting two), half and twice: one pass of 3 repeats each on js16 and
s16, load 8 to 10, results equal to the CPU's, nothing retried. GPU us a device product
(js16, s16), a buffer's mean GPU ms, and B2's wall against the CPU's in the same process:

| budget | G1 product, C | a G1 buffer | G1 public key scale product | G2 product, B2 | a G2 buffer | B2, Metal / cpu, js16 | s16 |
|---|---|---|---|---|---|---|---|
| 4,096 | 3.23, 3.23 | 13 | 2.6 | 20.7, 21.6 | 42 to 44 (2,048 threads) | 1,132 / 419 | 2,595 / 925 |
| 8,192, shipped | 2.11, 2.12 | 17 | 1.7 to 1.9 | 11.65, 11.76 | 46 to 49 (4,096) | 645 / 396 | 1,445 / 911 |
| 16,384 | 2.48, 2.79 | 39 to 45, the longest 56 to 70 | 1.7 to 2.0 | 7.9, 7.8 | 59 to 61, the longest 60 to 69 (8,192) | 443 / 432 | 961 / 959 |

A G2 buffer takes 42 to 61 ms whether it holds 2,048 or 8,192 threads, so a G2 product's
GPU time falls 1.5 to 1.8x with each doubling and at 8,192 threads B2 is at the CPU's wall.
A G1 buffer is past its knee at 16,384: C's wall goes from 686 to 791 ms on js16 and 662 to
848 on s16. This is the sensitivity, not a setting: `ceremony.rs` records buffers of 120 ms
killed for "Impacting Interactivity" and a 2^15-product one lost in a 2^18 transform, and
six segment runs of 60 to 70 ms buffers that survived do not clear that.

### The commands on Metal

GPU ms a command, by command buffer label (`gpu.sh`, the third of three runs; the three
agree within 0.5%, load 18 to 39):

| command | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| setup: products (compose) | 1,446.9 in 63 | 2,607.5 in 101 | 5,763.9 in 250 | 10,447.1 in 401 |
| setup: multiexp (digits, accumulate, merge, reduce) | 31.4 in 16 | 42.3 in 10 | 59.4 in 18 | 121.9 in 16 |
| setup: GPU total / command wall | 1,478 / 1,785 | 2,650 / 3,077 | 5,823 / 6,872 | 10,569 / 11,948 |
| contribute: secret products | 202.3 in 11 | 238.6 in 13 | 623.2 in 34 | 807.8 in 44 |
| beacon: products | 148.4 in 11 | 179.5 in 13 | 556.1 in 40 | 693.3 in 50 |
| verify exact: GPU total | 1,472 | 2,654 | 5,822 | 10,502 |
| verify random: products (C) | 629.6 in 37 | 611.6 in 36 | 2,490.6 in 147 | 2,428.5 in 141 |
| verify random: multiexps | 163.8 in 22 | 301.9 in 28 | 499.6 in 42 | 1,011.1 in 63 |

Additivity, ms:

| command | js16 | s16 | js18 | s18 |
|---|---|---|---|---|
| setup: the CPU's read, H points and H hash + Metal's five composes / CLI | 1,696 / 1,785 | 2,950 / 3,077 | 6,665 / 6,872 | 11,990 / 11,948 |
| setup: the segments' GPU sums / the command's GPU total | 1,476 / 1,478 | 2,641 / 2,650 | 5,834 / 5,823 | 10,539 / 10,569 |
| contribute: subgroup check + the two secret calls / CLI | 263 / 310 | 292 / 354 | 749 / 856 | 941 / 1,006 |
| beacon: subgroup check + the two public calls / CLI | 331 / 377 | 349 / 396 | 679 / 779 | 876 / 1,038 |

The GPU sums add to the command's within 0.4%. The wall adds to 95 to 100% for setup. The
key-scale commands leave 46 to 162 ms: the engine's 26 ms, whatever the first secret call
pays cold, and the copy, write and fsync that the CPU's command fits in 8 to 35 ms. The
secret library's compile was not timed on its own.

## Flat in n, and what does not track the work

- **The Metal public key scale is flat at 146 to 158 ms a call at 2^16**, whatever the
  points (35,537, 60,003 or 65,536), with the device done in 53 to 95 ms. The CPU's share
  goes out in batches of 4,096 points, a batch a thread, and a batch is one thread's 4,096
  ladders: 4,096 x 36 us = 147 ms. With the share off the same calls take 71.5 and 117.5
  ms. It is why Metal's beacon is 0.81 of the CPU's at js16 and 1.57x the CPU's on
  js_2x2_d16 (246 ms against 157). At 2^18 the share pays: 208 and 390 ms with it, 269
  and 464 without.
- **Metal's engine: 26 ms a process**, every command, before any work.
- **A compose task is 4,096 ladder terms on one thread**, so a section of fewer than 12
  tasks does not fill the pool and costs at least one task. js_1x1_d8 (2^12): C is 12
  tasks, A 3, B1 4 and B2 4 (12,602 G2 ladder terms), the CLI's stages are C 0.1, A 0.0 to
  0.1, B1 0.1 and B2 0.2 s, and setup is 378 ms on either backend where js_2x2_d16, with 3x
  the constraints, is 577. js16's A (18 tasks) is 2.65 us a ladder term where js18's is
  2.35.
- **The L check's two multiexps** are 19.4 ms for 35,537 bases, 30.0 for 60,003, 28.5 for
  140,789 and 45.6 for 240,003: 0.55 us a base at js16 and 0.19 at s18 (3 live windows;
  one range at 2^16, eight at 2^18).
- **The subgroup check** gets cheaper a point with the block, from its wider windows: G1
  272 ns at 2^16 and 193 at 2^18, G2 658 and 534. The Lagrange read is 98 to 99 ms at 2^16
  and 280 to 286 at 2^18, 2.9x for 4x the points.
- **Process start and the opens**: 10 to 15 ms (tiny_mul on the CPU).
- **The stage fsync is flat at under 2 ms** and the write is 5 to 28 ms: neither is a
  segment.
- **Not flat but not additive**: A in the command on s18, above.
- Everything else tracks its work: a constant-time ladder 4.92 to 5.20 us a point at all
  four sizes, a public one 4.02 to 4.16, a G1 device product 2.10 to 2.14 us of GPU time
  and a G2 one 11.65 to 11.82, a secret device product 2.23 to 2.29.

## Where Metal loses to the CPU, and where it wins

1. **B2 compose, 1.6 to 1.8x slower, every size.** A G2 product is 11.7 us of GPU time
   (85 k/s) and the CPU's pool does a G2 ladder term in 4.6 to 5.1 us wall, so the device
   is 2.3 to 2.6x slower than twelve threads at the same job, and it gets 65% of the terms.
   All on the device B2 is 2.4 and 2.6x the CPU (975 against 410 ms on js16, 3,887 against
   1,469 on js18). It is the whole of setup's and the exact check's loss: s18's setup is
   1.05 s behind the CPU and B2 alone is 2.28 s behind. The kernel's buffers are 4,096
   threads and a G2 buffer's time barely depends on its threads (the budget table): at
   8,192 a product is 7.8 us and B2 is level with the CPU. For scale, the constant-time G2
   key scale on the same device does a product in 6.03 us with 128 doublings and 67
   complete additions, in buffers of 8,192 threads.
2. **C compose on the js circuits, 1.15 to 1.19x slower** (parity on the synthetic ones).
   A device product costs 2.11 us whatever the sum it belongs to; the CPU shares a sum's
   doublings, so its term costs 1.6 us at js18's 12.8 terms a sum and 1.8 at s18's 6.
3. **The public key scale at 2^16 and below**: the flat 147 ms above.
4. **Small keys**: the engine's 26 ms, and js_2x2_d16's setup 702 ms against 577.
5. **Under load the device does not care**: the reverse of a loss. At load 14 to 149
   Metal's contribute moved 2% where the CPU's moved 31%.

Metal wins the key scales, 2.5 to 3.0x at 2^18 (secret 0.33 to 0.34 of the CPU's wall,
public 0.36 to 0.40), the multiexps (IC 0.61 to 0.77) and A and B1 where sums are short
(0.71 to 0.88, js18's B1 the exception at 1.04). Per product the device is 2.2 to 2.3x the
12-thread CPU on a G1 key scale (1.72 and 2.25 us against 4.0 and 5.0) and 1.7x on the
constant-time G2 one (6.0 against 9.9 to 10.2).

## Ranking by absolute time

One run of each of the five commands at power 18, s, from the segment medians (CPU) and
the segments with GPU-timed device parts (Metal). Compose and the key scales are where the
two differ.

| segment | where | s18 cpu | s18 metal | js18 cpu | js18 metal |
|---|---|---|---|---|---|
| compose, G1 (IC, C, A, B1) | setup, exact (again), random (IC, C) | 15.49 | 14.52 | 9.20 | 10.24 |
| compose, G2 (B2) | setup, exact | 7.13 | 11.66 | 3.00 | 5.23 |
| key scale, constant time | contribute | 2.47 | 0.84 | 2.00 | 0.67 |
| key scale, public | beacon | 2.03 | 0.78 | 1.62 | 0.60 |
| subgroup checks (Lagrange blocks x3, sections 8 and 9 x4, reduce) | all five | 1.45 | 1.45 | 1.27 | 1.27 |
| random check's multiexps (combine, reduce) | random | 1.14 | | 0.89 | |
| H check without its subgroup check | exact, random | 0.48 | 0.48 | 0.46 | 0.46 |
| csHash of 3, 5 to 8 (beside, serial) | setup, exact | 0.23 | 0.23 | 0.14 | 0.14 |
| L check's multiexps | exact, random | 0.09 | 0.09 | 0.06 | 0.06 |
| H hash | setup, exact, random | 0.10 | 0.10 | 0.11 | 0.11 |

Compose rows: setup and the exact check run all five sections, the random check IC and C.
Metal's share of the random check's multiexps was not separated from its command (the
device's part is 1.01 s of GPU time on s18 and 0.50 on js18, beside the CPU's reductions).

## Not measured

- Power 19 and above: no BLS12-381 ptau past 2^18 on the machine.
- snarkjs on s18's final key (the three smaller ones pass).
- The secret library's compile and the Metal engine's start, apart: only their sum shows,
  as the 26 ms of a no-work command and the first call's 10 to 20 ms.
- A quiet machine. The CPU commands and the pool segments are upper bounds.
- The cause of A's 0.65 s in the command on s18.
- The Metal G2 secret key scale inside a phase-2 command: phase 2 has none.
- `secret_buffer_sizes` past the shipped 8,192 threads: the crashed run tried G2 buffers of
  2^15 and 2^17 threads and the GPU hung ("Caused GPU Hang Error", then every retry
  ignored). Its unchecked timings are not used here.
- E-core and P-core shares of a segment.

## Reused from the crashed run, and re-run

The first Lane 0b agent crashed during `secret_buffer_sizes` (above). Kept from it, each
finished and checked before the crash: the inputs, Phase 0 run 1 (6 rounds), the counts,
CPU segment passes b to d (and a fifth on js16), Metal segment passes b and c, `gpu.sh`,
the pinned-entropy contributions, the share-off pass, the subgroup and fsync probes. Done
after it: Phase 0 run 2 (5 rounds), a CPU and a Metal segment pass at load 2 to 15 (e), a
CPU pass with the probe's new result checks (f), the BLAKE2b and Fr intrinsics, the
ladder probe again with its check (the crashed run's unchecked ladder figures agree within
2% and are not used), the small keys, the G2 secret key scale, the `throughput` test,
snarkjs, the buffer-size pair. Its two probe files were complete and are committed as
they were, with `intrinsics` and the checks added.

## Commands

Build, in the worktree, its own target:

```sh
cargo build --release --locked -p snarkrs
cargo build --release --locked -p snarkrs-ceremony --example bls_ceremony_trace
cargo build --release --locked -p snarkrs-metal --example bls_cer_phase2 --example bls_secret_steps
cargo build --release --locked -p snarkrs-msm --example bls_ladder
```

`B` is `target/release/snarkrs`, `E` `target/release/examples`, `PT`
`bench/ptau/bls12381_local_18.ptau`, `R` the input's r1cs, `P` its power, `D` a directory a
round's files are in with `pot_final.ptau` linked to `PT`.

Inputs:

```sh
circom js_4x4_d32/circuit.circom -p bls12381 --r1cs --O2 -o js_4x4_d32 -l $CIRCOMLIB -l bench/circuits
$E/bls_ceremony_trace synth 60000 s60k.r1cs
$E/bls_ceremony_trace synth 240000 s240k.r1cs
```

A round of Phase 0, `b` in `cpu metal`, `r` the round (`p0.py` times each with `wait4`):

```sh
HASH=0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20
$B -v groth16 setup $R $PT c0_$b.zkey --backend $b                # cmp with round 0's c0.zkey
$B zkey contribute c0.zkey c1r_$b.zkey --name=z1 -e=bench$r --backend $b
$B zkey verify init c0.zkey $PT c1r_$b.zkey                       # the contribution's check
$B zkey beacon c1.zkey cb_$b.zkey $HASH 10 --name=zb --backend $b # cmp with round 0's cb.zkey
$B -v zkey verify r1cs $R $PT cb.zkey --backend $b
$B -v zkey verify r1cs $R $PT cb.zkey --check=random --backend $b
snarkjs zkey verify $R $PT cb.zkey
```

Counts and segments:

```sh
$E/bls_ceremony_trace phase2-counts $P $R
$E/bls_cer_phase2 counts $R $PT
$E/bls_ceremony_trace phase2 $P $D $R 5            # 3 at power 18
$E/bls_cer_phase2 segments $R $PT $D/c0.zkey 5     # 3 at power 18
G16_BLS_METAL_CPU_SHARE_G1=0 G16_BLS_METAL_CPU_SHARE_G2=0 $E/bls_cer_phase2 segments $R $PT $D/c0.zkey 3
G16_BLS_CER_BUDGET=16384 $E/bls_cer_phase2 segments $R $PT $D/c0.zkey 3   # and 4096
```

A command's command buffers (`gpu.sh` sums the `[cb]` lines' `gpu` field by label):

```sh
G16_METAL_CB_TIMES=1 G16_BLS_METAL_PROFILE=1 $B groth16 setup $R $PT g0.zkey --backend metal
```

Pinned entropy, and the G2 secret key scale:

```sh
$E/bls_secret_steps zkey-contribute $D/c0.zkey sc_cpu.zkey cpu
$E/bls_secret_steps zkey-contribute $D/c0.zkey sc_metal.zkey metal && cmp sc_cpu.zkey sc_metal.zkey
$B powersoftau new bls12381 15 p15.ptau
$E/bls_secret_steps contribute p15.ptau p15_cpu.ptau cpu
G16_METAL_CB_TIMES=1 G16_BLS_METAL_PROFILE=1 $E/bls_secret_steps contribute p15.ptau p15_metal.ptau metal
cmp p15_cpu.ptau p15_metal.ptau
```

Intrinsics:

```sh
$E/bls_ladder 1024 7; RAYON_NUM_THREADS=8 $E/bls_ladder 1024 7; $E/bls_ladder 256 7 s1; $E/bls_ladder 256 7 s2
$E/bls_ceremony_trace subgroup 18 $D 5             # RAYON_NUM_THREADS=8, and =1 at power 16
$E/bls_ceremony_trace intrinsics 18 7
G16_BLS_CER_BENCH_LOG=17 cargo test --release --locked -p snarkrs-metal --lib bls12_381::ceremony::tests::throughput -- --ignored --nocapture --test-threads=1
```

`fsync.py DIR MB...` writes `MB` MiB of random bytes, times `os.write`, `os.fsync`, then
the same file again under `fcntl(F_FULLFSYNC)`, and a rename; median of 5. Load before a
block: `uptime; ps -Ao pid,pcpu,comm -r | head`.
