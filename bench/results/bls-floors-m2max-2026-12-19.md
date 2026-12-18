# BLS12-381 on the M2 Max, CPU and Metal: floors per segment and headroom, proving and ceremony phase 2, 2026-12-19

Phase 2 of the intrinsic workflow for `BlsCpuBackend`, `BlsMetalBackend` and the five phase-2
commands (`groth16 setup`, `zkey contribute`, `zkey beacon`, `zkey verify r1cs` exact and
random) on the CPU engine and on `--backend metal`. A floor per segment from the counts,
intrinsics and segment times of `bls-prove-m2max-2026-12-18.md` and
`bls-phase2-m2max-2026-12-18.md`, then one ranking by absolute headroom. Analysis only,
nothing was run; source read at `dc128874`. Op counts and constants were checked against
`msm/src/bls12_381/mod.rs` (`window_size`, `ranges`, `msm_scan`), `groth16/src/bls_cpu.rs`
(`msm_threads`, `merged_msms`), `metal/src/bls12_381/msm.rs` (`Submit`, `encode_plan`),
`metal/src/bls12_381/backend.rs` (`steer`, `cpu_g2_grouped`), `metal/src/bls12_381/ceremony.rs`
(`mul_sums`, `apply_key`, `BUDGET`, `CPU_SHARE`, `CPU_TASK`), `ceremony/src/bls.rs`
(`compose_tasks`) and `field/src/bls12_381/subgroup.rs` (`shape`).

Two floors where they differ:

- **(a)** today's algorithm and schedule on today's kernels at their measured roof. Where a
  CPU pool and the device work side by side, (a) is the best split of the two.
- **(b)** the best algorithm I know on the same kernels. Where I know nothing better, (b)
  is (a).

## Result

Larger size: js_16x16_d32 at 2^18 for a proof (ms), the synthetic 240k circuit at 2^18 for
the commands (s). Measured is the shipped code: the trace's proof on the CPU, the shipped
buffers on Metal, run 1's CLI medians for the commands.

| path, backend | measured | (a) | (b) | ratio (a) / (b) |
|---|---|---|---|---|
| prove, CPU, ms | 497.8 | 386 | 195 | 1.29 / 2.55 |
| prove, Metal, ms | 128.5 | 82.6 | 54.5 | 1.56 / 2.36 |
| phase 2, CPU, all five, s | 31.62 | 26.4 | 23.0 | 1.20 / 1.38 |
| phase 2, Metal, all five, s | 30.88 | 14.3 | 11.3 | 2.15 / 2.73 |

| command, s18, s | cpu meas | (a) | (b) | metal meas | (a) | (b) |
|---|---|---|---|---|---|---|
| groth16 setup | 10.90 | 8.90 | 7.48 | 11.95 | 5.15 | 4.00 |
| zkey contribute | 2.59 | 2.42 | 2.42 | 1.006 | 0.78 | 0.64 |
| zkey beacon | 2.15 | 2.01 | 2.01 | 1.038 | 0.745 | 0.59 |
| zkey verify, exact | 11.18 | 9.16 | 7.71 | 12.25 | 5.41 | 4.23 |
| zkey verify, random | 4.81 | 3.94 | 3.34 | 4.64 | 2.25 | 1.86 |

js18, the same five: cpu 5.27 / 4.56 / 4.17, 2.085 / 1.94 / 1.94, 1.737 / 1.61 / 1.61,
5.73 / 4.80 / 4.39, 3.75 / 3.15 / 2.76; metal 6.87 / 2.85 / 2.36, 0.856 / 0.635 / 0.52,
0.779 / 0.61 / 0.48, 7.24 / 3.09 / 2.58, 4.16 / 2.00 / 1.66. The smaller sizes are at the
end.

What the floors say, before the tables:

1. **The CPU is close to floor (a) everywhere.** Every CPU ladder, fill and compose runs
   its model op count at the kernel's own one-thread cost; what is left is the pool. The
   floors assume the 12 threads are worth 9.4 P cores (derived); the kernels measured 8.0
   to 8.4 (under load). At 8.0 to 8.2 the CPU proof is 1.10 to 1.13x its floor, the composes
   0.95 to 1.17x and the key scales 0.93x. The one CPU item that is not the pool is A's 0.65 s in the
   s18 command.
2. **Metal's ceremony loss is the split, not the kernels.** The public paths hand the CPU
   a fixed 200 permille (G1) and 350 (G2) of the terms. The pool does a compose term in 1.6
   to 2.9 us (G1) and 4.6 to 5.0 (G2); the device does one in 2.1 and 11.7. So the device
   is given most of a job it is slower at while 12 threads sit idle for about three quarters of
   every compose. Splitting by the two rates, as the secret key scale already does, puts s18's
   setup at 6.3 s with today's measured rates (11.95 today, 10.90 on the CPU alone) and at
   5.15 at the roofs.
3. **The largest (b) item on a proof is a port, not research**: the Metal backend groups
   the witness by value (23,994 distinct of 138,292 at 2^18) before its MSMs; the CPU
   backend does not. Grouped, A, B1, B2 and L are 74 ms of floor against 263.
4. **Every short chain on the device costs by latency.** A dispatch of chains of `k` steps
   cannot finish under `k` x one SIMD group's step (46 us a G1 madd, 64 an add, 174 a G2
   madd), whatever its width. That is the ones sums (at floor), the reduces (at floor), the
   G2 product buffers (28.9 ms for 4,096 threads or 65,536), the G2 accumulation pieces of
   2,048 threads, and, by the count of pieces, the 15.5 ms that the profile cuts take off a
   proof.

## Assumptions the floors rest on

1. **The pool is worth 9.4 P cores**: 8 + 4 x 0.35, the proving note's derived figure.
   Load bearing for every CPU floor, and not measured: the fill probe reads 8.0x one thread
   on 12 (27.6 against 221 ns with the sum), the ladders 8.1 to 8.4x, 8 threads 7.4 to
   7.7x. Both notes say the E cores were never free of the indexing daemons, so the
   measured figures are lower bounds on the pool. If the pool is 8.2, every CPU floor here
   rises 15% and the ranking does not change.
2. **One-thread kernel costs are the roof of today's CPU kernels**, P core, best of 15, not
   moved by load: G1 batched affine insert 180 ns (a slope step of a ladder is the same
   operation: 6 model Fq-mul, so 30.0 ns a model Fq-mul, which reproduces the public ladder:
   1,192 x 30.0 = 35.8 us against 35.9 to 36.8 measured), G2 insert 508 (33.9 ns a model
   Fq-mul at 15), XYZZ madd and add 275.5 and 382.5 (G2 862.5 and 1,212), so a bucket of a
   running sum 658 (G2 2,075), Fr mul 11.7, Fr add or sub 1.35, Fq inversion 3,455, G1
   constant-time ladder 43.7 us, G1 public 35.9.
3. **No better field kernel is assumed on aarch64.** `mont_mul6` at 25.4 ns is taken as the
   multiplier. The x86 floors had IFMA lanes to reach for; nothing here plays that part
   (NEON has no 64-bit multiply high), so kernel headroom is zero by assumption.
4. **Device rates are the chain probe's, GPU time, at the width a dispatch has.** Whole GPU
   (2^18 threads and up): Fq mul 2,029 M/s, Fr mul 4,876, G1 madd 177, add 108 (104 to
   112), dbl 193, G2 madd 46, add 27.2, dbl 55.5. At 2^14 threads: G1 madd 126.5, add 88.6,
   dbl 141.6, G2 madd 32.1, add 20.8, dbl 39.2. One SIMD group, us a step: G1 madd 46.0,
   add 64.3, dbl 38.7, G2 madd 174, add 251, dbl 149, Fr mul 1.0. Floor (a) takes the rate
   of the width today's schedule dispatches; (b) may widen it.
5. **A dispatch's floor is the larger of ops over rate and chain length x one group's
   step.** Measured dispatches sit 1.5 to 1.75x over the pure latency figure when they are
   latency bound (H reduce 8.1 against 5.4 ms, a G1 product buffer 17 against 9.8, a G2 one
   47 against 28.9); the floors use the pure figure.
6. **Buffers must stay short.** `ceremony.rs:58-63` records 120 ms buffers killed for
   "Impacting Interactivity" and the phase-2 note 60 to 70 ms ones surviving six runs. (b)
   for the device widens dispatches by cutting work in time (a dispatch does a few ladder
   windows or a few slice entries for every thread, state kept in device memory), not by
   lengthening buffers. That is a design assumption, not a measurement.
7. **CPU and device rates add** when both run: measured on the secret key scale (502,147
   points in 845 ms is 0.594 M/s against 0.200 for the pool plus 0.417 for the device).
   Host work for a device product (pack, one XYZZ add into its sum, its share of a
   normalisation) is 0.5 to 1.6 us of one thread; in the split floors as +4%.
8. **Unmeasured and estimated**: GLV split and scan 60 thread-ns a scalar; Fr add on the
   device 30 G/s; G1 on-curve 75 ns and G2 250 a point; gather and decode 50 ns a compose
   term; host grouping, plans and scrub 2.0 of the 4.16 ms measured; a batched affine
   bucket reduction at 2 inserts a bucket (360 ns G1, 1,016 G2) for (b).
9. **The algorithm class is fixed as on x86**: one base table, GLV halves, signed digits,
   batched affine. Precomputed window multiples of the key's bases are outside the floors.
   Sized for the coordinator: on Metal they would take H's merge and reduce from 10.7 ms
   to about 1.5 for 478 MiB of device memory at 2^18; on the CPU they are worth 5 ms.
10. **Formats, bytes, csHash and the security of every check are fixed.** Subgroup checks
    stay 64 bits; the exact check stays exact.
11. **The witness's repeats are the circuit's**: 5.8 members a value at 2^18 and 4.4 at
    2^17 on these js circuits. On a witness with no repeats the grouped (b) is (a).
12. **`lagrange_scalars` are zero past the constraints** (my reading: one scalar a
    constraint row), so the random check's three Lagrange multiexps carry 140,261 of
    262,144 nonzero scalars on js18 and 240,000 on s18. The probe times them alone on
    262,144 random scalars; the floors scale its figure by 0.535 and 0.92. This is what
    makes the command's 0.6 s stage on js18 possible at all (the probe's parts sum to 1.0).

Load: one-thread CPU numbers and GPU times do not move with it, so the floors do not.
Whole-pool measured segments are upper bounds on a quiet machine (3 to 12% spread between
passes), so every CPU headroom below is an upper bound, and the Metal ones are not
affected.

## Per-op floor costs

CPU, wall ns over the pool at 9.4:

| op | arithmetic | floor | measured today |
|---|---|---|---|
| G1 insert, or one affine ladder step | 180 / 9.4 | 19.1 | 27 to 38 a proof's insert (thread-ns x 1/12), 23 to 29 a compose step |
| G2 insert | 508 / 9.4 | 54.0 | 93 a proof's insert |
| G1 bucket of a running sum | (275.5 + 382.5) / 9.4 | 70 | not separated |
| G2 bucket of a running sum | 2,075 / 9.4 | 221 | not separated |
| G1 public ladder, a point | 35.9 us / 9.4 | 3.82 us | 4.02 to 4.16 in the beacon |
| G1 constant-time ladder | 43.7 us / 9.4 | 4.65 us | 4.92 to 5.20 in contribute |
| Fr butterfly | (11.7 + 2.7) / 9.4 | 1.53 | 2.2 (26 thread-ns a mul) |
| subgroup check, a G1 point at 2^18 | (6 x 180 + 0.375 x 382.5 + 75 + 19) / 9.4 | 140 | 193 |
| subgroup check, a G2 point at 2^18 | (6 x 508 + 0.375 x 1,212 + 250) / 9.4 | 399 | 534 |

Device, GPU us a product, from assumption 4 and 5:

| kernel | ops | whole-GPU rate | at today's width | latency of one buffer | measured |
|---|---|---|---|---|---|
| G1 product, compose or public key scale | 132 dbl + 73 full adds | 132 / 193 + 73 / 108 = 1.36 | 2^14 rates: 1.76 | 9.8 ms, 1.20 us at 8,192 | 2.11, 1.72 |
| G2 product, compose | 68 dbl + 75 adds | 68 / 55.5 + 75 / 27.2 = 3.98 | 4,096 threads are latency bound: 7.06 | 28.9 ms | 11.7 (7.8 at 8,192 threads) |
| G1 secret product | 128 dbl + 75 complete adds, 66 scans | 1.45 | 1.75 | 9.8 ms | 2.23 to 2.29 |

## Proving, CPU

MSM floor (a) = the trace's own counts at assumption 2's costs, over 9.4: `affine adds x
180 + side madds x 275.5 + sum madds x 275.5 + sum adds x 382.5 + scalars x 60` (G2: 508,
862.5, 1,212). Each MSM alone, and the four joined, ms:

| segment | arithmetic, 2^18 | bound | (a) 2^17 | (a) 2^18 | (b) 2^17 | (b) 2^18 | measured 2^17 / 2^18 | ratio (a), 2^18 | headroom (a) / (b), 2^18 |
|---|---|---|---|---|---|---|---|---|---|
| gather | 980,482 Fr mul x 11.7 + 740k L2 reads and adds x 2.9 = 13.6 ms-thread, 24 MiB written | compute | 0.8 | 1.5 | 0.8 | 1.5 | 1.68 / 2.84 | 1.9 | 1.3 |
| NTT x3 | 15.73 M mul x 11.7 + 14.16 M butterflies x 2.7 = 222 ms-thread; (b) drops the 1.57 M scaling multiplies | compute | 11.2 | 23.6 | 10.2 | 21.7 | 16.9 / 34.5 | 1.46 | 10.9 / 12.8 |
| pointwise | 262,144 mul = 3.1 ms-thread, 32 MiB of traffic at 110 GB/s | bandwidth | 0.25 | 0.5 | 0.25 | 0.5 | 0.58 / 0.91 | 1.8 | 0.4 |
| msm A | 2,656,496 x 180 + 4,861 x 275.5 + 79,190 x 275.5 + 79,115 x 382.5 + 8.4 = 540 | compute | 30.7 | 57.5 | 8.6 | 13.1 | 46.4 / 74.4 | 1.29 | 16.9 / 61.3 |
| msm B1 | 1,504,451 x 180 + 122,055 x 275.5 + 131,393 x 382.5 + 5.6 = 360.5 | compute | 21.1 | 38.3 | 8.2 | 12.2 | 32.5 / 59.4 | 1.55 | 21.1 / 47.2 |
| msm B2 | the same counts at 508, 862.5, 1,212 = 1,035 | compute | 60.7 | 110.1 | 22.8 | 34.1 | 85.2 / 151.5 | 1.38 | 41.4 / 117.4 |
| msm H+L | 6,916,332 x 180 + 284,158 x 275.5 + 263,311 x 382.5 + 24 = 1,449 | compute | 78.3 | 154.2 | 60.3 | 110.8 | 108.9 / 211.0 | 1.37 | 56.8 / 100.2 |
| MSMs joined, in the proof | sum of the four: 3,384.5 ms-thread | compute | 190.9 | 360.1 | 100.5 | 171.2 | 258.8 / 459.5 | 1.28 | 99.4 / 288.3 |
| assemble | constant | | 0.2 | 0.2 | 0.2 | 0.2 | 0.17 | 1.0 | 0 |
| prove | | | 203 | 386 | 112 | 195 | 277.1 / 497.8 | 1.29 | 112 / 303 |

H alone 105.6 (measured 144.8), L alone 57.9 (75.1). At a pool of 8.0 the joined MSMs'
floor is 423 and the proof's 453: 1.10x.

Floor (b), per MSM:

- **H** (dense, no repeats): the best window with the running sum as batched affine
  additions over the windows' bucket chunks (assumption 8): c 15, `9 x (524,288 x 180 +
  16,384 x 360) = 902` ms-thread, + 15.7 of split and scan, 97.7 ms. That is level with
  (a) by the trace's counts (H's share of the merged MSM is 97): H has no algorithmic
  headroom here.
- **A, B1, B2, L grouped by witness value**, as `BlsMetalBackend` plans them
  (`backend.rs:546-572`, the CPU's own version of it for G2 at `backend.rs:1045-1085`):
  sum each value's bases with batched affine additions, then one GLV Pippenger over the
  23,994 distinct values (47,988 entries). G1: `10 x (47,988 x 180 + 4,096 x 360) = 101.1`
  at c 13, + pre-sum `114,300 x 180 = 20.6` (A, L) or `66,500 x 180 = 12.0` (B1), 13.1,
  13.1 and 12.2 ms. G2: `10 x (47,988 x 508 + 4,096 x 1,016) = 285.4` + `66,500 x 508 =
  33.8`, 34.1 ms. Grouping (one parallel sort of 138,292 indices) 1 ms. 73.5 ms for the
  four against 263 at (a) and about 336 measured.

## Proving, Metal

A segment's floor is assumption 5's. GPU ms; measured is the profile's segment, and the
shipped total is on its own row.

| segment | arithmetic, 2^18 | bound | (a) 2^17 | (a) 2^18 | (b) 2^17 | (b) 2^18 | measured 2^17 / 2^18 | ratio (a), 2^18 |
|---|---|---|---|---|---|---|---|---|
| gather | 980,482 Fr mul / 4.88 G/s = 0.20, + 24 MiB written and 740k row reads 0.15 | compute | 0.2 | 0.35 | 0.2 | 0.35 | 0.73 / 1.24 | 3.5 |
| transforms x3 | 14.94 M mul / 4.88 G/s = 3.06, + 28.3 M add and sub 0.9 | compute | 1.9 | 4.0 | 1.9 | 4.0 | 2.37 / 4.86 | 1.2 |
| witness pre-sum | 414,843 madd / 145 M/s (71,982 threads) = 2.86; (b) / 177; chains of 32 x 46 us = 1.47 | compute, latency at 2^17 | 1.47 | 2.86 | 1.47 | 2.34 | 1.49 / 3.21 | 1.12 |
| witness digits | launch and a scan | | 0.09 | 0.1 | 0.09 | 0.1 | 0.09 / 0.12 | 1.2 |
| witness accumulate | 1,712,472 full adds / 88.6 M/s (pieces of 2^14 threads) = 19.3; (b) affine pre-sums, so madds at 177: 9.7 | compute | 13.8 | 19.3 | 6.9 | 9.7 | 16.26 / 23.58 | 1.22 |
| witness merge | 27,000 spill adds 0.3, + the fat rows of a 2-bit top window (4 of 1,024 buckets) 0.7 | latency | 1.0 | 1.0 | 0.5 | 0.5 | 1.86 / 2.23 | 2.2 |
| witness reduce | 350,208 adds / 108 + 184,320 dbl / 193 = 3.24 + 0.96 | compute | 3.5 | 4.2 | 3.5 | 4.2 | 4.58 / 5.36 | 1.28 |
| ones sums | 3 dispatches x (4 madd x 46 + 6 folds x 64.3 us); (b) 646 madds on one CPU thread, 0.18 ms beside | latency | 1.43 | 1.71 | 0 | 0 | 1.50 / 1.77 | 1.04 |
| H digits | 37.9 MiB written, 16 MiB read | bandwidth | 0.2 | 0.3 | 0.2 | 0.3 | 0.34 / 0.63 | 2.1 |
| H accumulate | 4,962,435 madds / 126.5 M/s (pieces of 2^14 threads) = 39.2; (b) / 177 = 28.0 | compute | 20.7 | 39.2 | 14.8 | 28.0 | 27.28 / 51.36 | 1.31 |
| H merge | 77,824 spills / 177 = 0.44, + fat rows of the 7-bucket top window 0.8 | latency | 1.0 | 1.2 | 1.0 | 1.2 | 1.45 / 2.58 | 2.2 |
| H reduce | a lane's chain: 76 adds x 64.3 + 13 dbl x 38.7 us | latency | 3.3 | 5.4 | 3.3 | 5.4 | 4.91 / 8.09 | 1.5 |
| GPU, sum | | | 48.6 | 79.6 | 33.9 | 56.1 | 62.86 / 105.03 | 1.32 |
| where the buffers are cut | none at the floor | | 0 | 0 | 0 | 0 | 5.4 / 15.5 | |
| GPU, shipped | | | 48.6 | 79.6 | 33.9 | 56.1 | 68.40 / 120.69 | 1.52 |
| host: pack, grouping and plans and scrub, launch and readback, assemble | 0.5 + 2.0 + 0.3 + 0.2 | | 2.0 | 3.0 | 2.0 | 3.0 | 4.8 / 7.2 | 2.4 |
| CPU B in G2 beside | grouped: 90,489 x 862.5 + normalise 14 + `11 x (47,988 x 508 + 2,048 x 2,075)` = 409 ms-thread | compute, hidden | 29 | 43.5 | 22.8 | 34.1 | 42.98 / 72.97 | 1.7 |
| best split | (b): GPU 56.1 against CPU 35.8; the CPU does a G1 insert in 19.1 ns, the GPU a madd in 5.65, so moving `g` of GPU time costs the CPU 3.4 g: `56.1 - g = 35.8 + 3.4 g`, g = 4.6 | | | | -2.3 | -4.6 | | |
| prove | | | 50.6 | 82.6 | 33.6 | 54.5 | 73.9 / 128.5 | 1.56 |

At (a) the CPU's B in G2 stays hidden (43.5 under 79.6), as today (73 under 107). At (b)
the two sides are 20 ms apart, so the split matters: the CPU's side holds B in G2, the ones
sums, the pre-sums' normalisation (71,982 points x 212 ns = 15 ms-thread) and about 5 ms of
GPU time's worth of the witness plan (most of A).

What (b) changes on the device: dispatches as wide as the GPU (assumption 6: every thread
of H's 77,824 in each dispatch, a buffer holding a quarter of each slice's entries, in place
of pieces of 16,384 threads); the witness pre-sums normalised on the CPU while H
accumulates, so the witness accumulation is mixed additions; the ones sums on the CPU.
Not in (b): GLV on the device. It leaves the entries alone and halves the bucket rows, which
is 3 to 4 ms of merge and reduce.

## Ceremony phase 2, CPU

Compose floor (a) = `model Fq-mul x 30.0 ns` (G2 33.9) `+ (rounds - lane ops / 1,024) x
3,455 ns` (the rounds a task pays past one inversion a 1,024 operations; G2 twice) `+ unit
terms and per-sum additions x 275.5 + slots x 212 (normalise) + terms x 50`, + the multiexp
slot at its own plan, over 9.4. (b) = a base's table built once for the terms that share it
(the x86 note's 0.88 on C and B2 and 0.83 on A and B1, on the synthetic circuit only; js
keeps 1.0), a task's rounds cut by list length so the extra inversions go, unit and per-sum
additions on the batched fill. ms:

| section | js16 meas / (a) / (b) | s16 | js18 | s18 | s18 ratio (a) | s18 arithmetic |
|---|---|---|---|---|---|---|
| IC | 15.9 / 7.6 / 7 | 43.7 / 29.1 / 26 | 53.2 / 27.3 / 24.5 | 151.4 / 100 / 90 | 1.5 | c 16: (8 x 480,002 + 240,001) x 180 + 9 x 32,768 x 658 + 14 = 943 ms-thread |
| C | 599.0 / 526 / 461 | 672.1 / 577 / 475 | 2,350.5 / 2,083 / 1,829 | 2,671.4 / 2,306 / 1,901 | 1.16 | 669.1 M x 30.0 = 20,073, rounds 1,353, additions 132, normalise 51, gather 72 = 21,680 ms-thread |
| A | 108.8 / 84 / 79 | 515.6 / 386 / 315 | 383.9 / 330 / 312 | 1,832.7 / 1,533 / 1,249 | 1.20 | 430.6 M x 30.0 = 12,918, rounds 358, the multiexp slot (nine full windows) 986, rest 150 |
| B1 | 169.3 / 134 / 123 | 435.5 / 357 / 288 | 610.0 / 530 / 488 | 1,679.6 / 1,428 / 1,154 | 1.18 | as A without the slot |
| B2 (G2) | 415.8 / 335 / 317 | 922.5 / 816 / 704 | 1,500.9 / 1,328 / 1,260 | 3,562.9 / 3,266 / 2,818 | 1.09 | 878.9 M x 33.9 = 29,768, rounds 554, additions 198, normalise 144, gather 36 |

At a pool of 8.2 the same floors are 1.15x higher and the composes are 0.95 to 1.17x of
them: the compose kernels run their counted work at the one-thread cost.

The other segments, ms. (b) is (a) where the column is blank.

| segment | where | arithmetic (2^18) | bound | (a) 2^16 | (a) 2^18 | (b) 2^18 | measured 2^16 / 2^18 | ratio, 2^18 |
|---|---|---|---|---|---|---|---|---|
| Lagrange read | setup, both verifies | 3 x 36.7 + 104.6 + decode 2.7. A G1 block: 1,572,096 inserts x 180 + 98,304 fold adds x 382.5 + on-curve 19.7 + 5 = 345 ms-thread | compute | 65.8 | 217.4 | | 99.0 / 280 to 286 | 1.3 |
| H hash | setup, both verifies | 262,144 differences x 180 + decode 26 + encode 13 = 86 ms-thread; csHash of 25.2 MB beside | compute | 2.3 | 9.2 | | 8.9 / 35.5 | 3.9 |
| H points, encode, write | setup | bytes | bandwidth | 5.8 | 18 to 32 | | 5.8 / 18 to 32 | 1.0 |
| key scale, constant time | contribute | points x 4.65 us | compute | 470 (js16), 584 (s16) | 1,874 (js18), 2,335 (s18) | | 513.6, 653.2 / 1,995.1, 2,469.1 | 1.06 |
| key scale, public | beacon | points x 3.82 us | compute | 386, 480 | 1,539, 1,918 | | 416.1, 522.0 / 1,620.4, 2,032.1 | 1.06 |
| subgroup check, sections 8 and 9 | contribute, beacon | points x 140 ns (171 at 2^16) | compute | 17.3, 21.5 | 56.4, 70.3 | | 27.9, 34.5 / 80.2, 95.6 | 1.4 |
| L check | both verifies | subgroup 33.6 + 2 x (3 windows x 240,003 x 180 + 24 x 1,024 x 658) / 9.4 = 31.0 | compute | 12.0, 19.0 | 39.6, 65.1 | | 29.7, 46.4 / 58.0, 94.6 | 1.45 |
| H check | both verifies | decodes 1.5, differences 5.0, on-curve 2.1, multiexp below lambda `8 x (262,144 x 180 + 32,768 x 658)` = 58.6, NTT 3.9, subgroup 36.7, full-width multiexp `10 x (524,288 x 180 + 3 x 4,096 x 658) + 15.7` = 110.7 | compute | 63.1 | 218.5 | 192 | 91.7 / 282.6 to 291.5 | 1.3 |
| random: combine and reduce, in the command | random | combine (2 x 110.7 + 312.4) x 0.92 = 491 (s18), x 0.535 = 286 (js18); reduce 520 (s18), 250 (js18): subgroup 33.6, 33.6, 95.8 and multiexps of 319,208 entries 68.8, 68.8, 198 | compute | 172, 309 | 535 (js18), 1,011 (s18) | 433, 846 | 200, 400 / 600, 1,300 | 1.1, 1.29 |
| rest: process, header, copy, write, fsync | all | bytes; the fsync is under 2 ms | bandwidth | 12 to 15 | 12 to 16 | | 8 to 35 | 1.0 |

(b) for the H check and the random check is the plan alone: windows chosen with a bucket at
its real weight and one range (the full-width G1 multiexp 97.7, the G2 one 272.5, the
below-lambda one 50.8), and `reduce`'s 128-bit scalars drawn below lambda so a base is one
entry and not 1.33 (48.5 and 134 ms for s18's G1 and G2). I know no better algorithm for
the key scales (one scalar, the chain within 5% of the shortest), the subgroup check, or
the exact check, as on x86.

## Ceremony phase 2, Metal

The device takes the composes, the IC and combine multiexps and the key scales; every other
segment is the CPU table's, unchanged. A side-by-side floor is `terms / (CPU rate + device
rate) x 1.04`, the CPU's rate from the table above (ms a term at (a) or (b)), the device's
from the per-op table: (a) 1.76 us a G1 product and 7.06 a G2 one (today's buffer widths),
(b) 1.36 and 3.98 (assumption 6). ms:

| section | js18 meas | today's shares at the roofs | (a), best split | (b) | s18 meas | today's shares at the roofs | (a), best split | (b) | s18 ratio (a) | s18 arithmetic, (a) |
|---|---|---|---|---|---|---|---|---|---|---|
| IC (device multiexp) | 36.1 | 20 | 20 | 20 | 93.9 | 56 | 56 | 45 | 1.7 | 4.56 M madds / 126.5 + digits, merge, reduce 11 + host 9 |
| C | 2,744 | 2,069 | 1,200 | 993 | 2,747 | 2,027 | 1,255 | 1,004 | 2.2 | 1,439,973 / (1 / 1.601 + 1 / 1.76) us = 1,207, x 1.04 |
| A | 330 | 239 | 168 | 144 | 1,605 | 1,070 | 780 | 629 | 2.1 | 720,000 / (1 / 2.13 + 1 / 1.76), slot on the device 56 |
| B1 | 620 | 466 | 294 | 250 | 1,392 | 1,014 | 698 | 551 | 2.0 | 720,000 / (1 / 1.98 + 1 / 1.76) |
| B2 (G2) | 2,615 | 1,501 | 884 | 673 | 5,830 | 3,304 | 2,068 | 1,478 | 2.8 | 720,000 / (1 / 4.54 + 1 / 7.06) |
| five composes | 6,345 | 4,295 | 2,566 | 2,080 | 11,668 | 7,471 | 4,857 | 3,707 | 2.4 | |

"Today's shares at the roofs" is the fixed 200 and 350 permille with both sides at their
kernel roofs: the device's side is the longer one in every row (`0.8 x terms x 1.76 us`,
`0.65 x terms x 7.06`), so the fixed share is what bounds the section. The same split by
rate at today's measured rates (no kernel changed): s18 C 1,473, A 922, B1 830, B2 2,560,
5,785 for the four against 11,574 today and 9,747 on the CPU alone.

Key scales and the commands, ms:

| segment | arithmetic (s18) | (a) js18 | (a) s18 | (b) js18 | (b) s18 | measured js18 / s18 | s18 ratio (a) |
|---|---|---|---|---|---|---|---|
| secret key scale, both sections | 502,147 / (1 / 4.65 + 1 / 1.75) us = 638, x 1.04; (b) device 1.45 | 533 | 664 | 477 | 594 | 668 / 845 | 1.27 |
| public key scale, both sections | 502,147 / (1 / 3.82 + 1 / 1.76) = 605, x 1.04; (b) device 1.36. Today's 200 permille at the roofs: 401,719 x 1.76 = 707 | 505 | 629 | 436 | 543 | 598 / 781 | 1.24 |
| subgroup check before the scale | CPU, 140 ns a point; (b) runs it beside the scale and discards the scaled points if it fails | 56.4 | 70.3 | in the split | in the split | 80.2 / 95.6 | 1.4 |
| engine, process, copy, write | 26 + 20 | 46 | 46 | 46 | 46 | 65 to 107 (contribute), 100 to 162 (beacon) | 1.4 to 3.5 |
| random: combine on the device beside the CPU's reduce | device 2 x 47 + 168 = 262 GPU ms at (a); CPU reduce 520; moving the two G1 reductions' multiexps to the device levels them | 250 | 390 | 150 | 290 | not separated; 1,011 GPU ms of multiexps on s18, 500 on js18 | |

In (b) the subgroup check's 661 ms-thread joins the pool's side of the split: `(502,147 +
70,300 x 0.215) / (0.215 + 0.690)` us = 572, x 1.04 = 594 for the secret one.

## Ranking by absolute headroom

One list across the four, at the larger size (s18 for the commands, js_16x16_d32 for a
proof), measured minus (a), then minus (b), in ms of wall, with the share of the command or
proof it is in. A command runs once a contribution and a proof once a request, so the two
paths' ms are not the same currency; the list is by ms as asked, and the proof's items are
at the bottom of it for that reason only.

| # | segment | path, backend | measured | (a) | (b) | headroom (a) | headroom (b) | of its command, (a) / (b) |
|---|---|---|---|---|---|---|---|---|
| 1 | B2 compose | phase 2, Metal: setup, exact | 5,830 | 2,068 | 1,478 | 3,762 | 4,352 | 31% / 36% of setup |
| 2 | C compose | phase 2, Metal: setup, exact, random | 2,747 | 1,255 | 1,004 | 1,492 | 1,743 | 12% / 15% of setup, 32% / 38% of random |
| 3 | A compose in the command | phase 2, CPU: setup, exact | 2,500 | 1,533 | 1,249 | 967 | 1,251 | 8.9% / 11.5% of setup |
| 4 | A compose | phase 2, Metal: setup, exact | 1,605 | 780 | 629 | 825 | 976 | 6.9% / 8.2% of setup |
| 5 | B1 compose | phase 2, Metal: setup, exact | 1,392 | 698 | 551 | 694 | 841 | 5.8% / 7.0% of setup |
| 6 | combine on the device beside the CPU's reduce | phase 2, Metal: random | 1,050, by subtraction | 390 | 290 | 660 | 760 | 14% / 16% of random |
| 7 | C compose | phase 2, CPU: setup, exact, random | 2,671 | 2,306 | 1,901 | 365 | 770 | 3.3% / 7.1% of setup, 7.6% / 16% of random |
| 8 | B2 compose | phase 2, CPU: setup, exact | 3,563 | 3,266 | 2,818 | 297 | 745 | 2.7% / 6.8% of setup |
| 9 | the beacon: public key scale, the check before it, the rest | phase 2, Metal: beacon | 1,038 | 745 | 589 | 293 | 449 | 28% / 43% of beacon |
| 10 | combine and reduce | phase 2, CPU: random | 1,300 | 1,011 | 846 | 289 | 454 | 6.0% / 9.4% of random |
| 11 | B1 compose | phase 2, CPU: setup, exact | 1,680 | 1,428 | 1,154 | 252 | 526 | 2.3% / 4.8% of setup |
| 12 | contribute: secret key scale, the check before it, the rest | phase 2, Metal: contribute | 1,006 | 780 | 640 | 226 | 366 | 22% / 36% of contribute |
| 13 | key scale, constant time | phase 2, CPU: contribute | 2,469 | 2,335 | 2,335 | 134 | 134 | 5.2% of contribute |
| 14 | key scale, public | phase 2, CPU: beacon | 2,032 | 1,918 | 1,918 | 114 | 114 | 5.3% of beacon |
| 15 | H check | phase 2, both: exact, random | 292 | 219 | 192 | 73 | 100 | 0.7% to 2% |
| 16 | witness MSMs (A, B1, B2, L) | prove, CPU | 336 | 263 | 73.5 | 73 | 263 | 15% / 53% of the proof |
| 17 | Lagrange read | phase 2, both: setup, exact, random | 286 | 217 | 217 | 68 | 68 | 0.6% of setup |
| 18 | IC | phase 2, CPU / Metal | 151 / 94 | 100 / 56 | 90 / 45 | 51 / 38 | 61 / 49 | 0.5% of setup |
| 19 | H MSM | prove, CPU | 123 | 97 | 97 | 26 | 26 | 5.2% of the proof |
| 20 | where the command buffers are cut | prove, Metal | 14.8 | 0 | 0 | 14.8 | 14.8 | 11.5% of the proof |
| 21 | H accumulate | prove, Metal | 51.4 | 39.2 | 28.0 | 12.2 | 23.4 | 9.5% / 18% |
| 22 | NTT x3 | prove, CPU | 34.5 | 23.6 | 21.7 | 10.9 | 12.8 | 2.2% / 2.6% |
| 23 | H reduce, the two merges | prove, Metal | 12.9 | 7.6 | 7.1 | 5.3 | 5.8 | 4.1% / 4.5% |
| 24 | witness accumulate | prove, Metal | 23.6 | 19.3 | 9.7 | 4.3 | 13.9 | 3.3% / 11% |
| 25 | host before and after, pack, launches | prove, Metal | 7.2 | 3.0 | 3.0 | 4.2 | 4.2 | 3.3% |
| 26 | ones sums, gather, transforms, pre-sum, the digits, witness reduce | prove, Metal | 17.2 | 13.5 | 11.3 | 3.7 | 5.9 | 2.9% / 4.6% |
| 27 | the CPU beside the GPU (best split) | prove, Metal | | | | 0 | 4.6 | 0 / 3.6% |

Ranked by (b) the only changes near the top are the CPU proof's witness MSMs (263 ms, level
with item 12) and the two Metal key-scale commands, which pass the CPU's B1.

By path, the same list: phase 2 on Metal 6.8 s of (a) headroom in setup alone, all of it the
five composes' split; phase 2 on the CPU 2.0 s in setup, a third of it A's 0.65 s in the
command and the rest the pool; a CPU proof 112 ms (a), 303 (b), 263 of the 303 the witness
grouping; a Metal proof 46 ms (a), 74 (b).

Item 3's measured figure is the CLI's A stage (2.5 s, 13 runs); alone it is 1,833, so 650 of
the 967 is the unexplained part and 300 the pool.

## Near floor, leave alone

- **The CPU key scales, 1.06x** (0.93x at a pool of 8.2). The ladder runs 1,192 model
  multiplications a point at the fill's own cost.
- **The CPU composes' kernels**, 1.09 to 1.20x at 9.4 and level at 8.2. What is over is the
  pool, not the ladder.
- **H's MSM on the CPU**: (b) is (a), and it is 1.27x.
- **The CPU's MSM plans.** Every plan in the trace is within 4% of the best window by
  operation count (see the lead below).
- **Metal's transforms (1.2x), pre-sum (1.12x), witness reduce (1.28x), witness
  accumulate (1.22x of today's width).**
- **Metal's ones sums and H reduce**: at the latency of their chains (1.04x and 1.5x of
  the pure figure, which measured dispatches never reach). Only a different design moves
  them: the ones sums to the CPU, the reduce to fewer rows.
- **The secret key scale's split**: the two sides finish within 10 ms of each other at
  2^18. Its 1.27x is the device kernel at 8,192 threads (2.26 us against 1.75).
- Decode, LEM encode, H points, the r1cs walks, the write, the stage fsync (under 2 ms),
  assemble, gather and pointwise on the CPU (1.7 ms between them).

## Over 3x, one hypothesis each

- **B2 compose on Metal, 2.8x of (a), 3.9x of (b), 3.8 s a setup.** The CPU takes a fixed
  350 permille (`ceremony.rs:225`, applied at `ceremony.rs:633`) of a job where the pool is
  2.4x the device; and a G2 buffer is 4,096 threads (`BUDGET` 2^13 over `WEIGHT` 2,
  `ceremony.rs:64`, `:223`), which is latency bound: 68 doublings and 75 additions at one
  group's step are 28.9 ms whether the buffer holds 2,048 threads or 65,536.
- **The device's G2 Pippenger, about 3.6x** (the random check's multiexps: 1,011 ms of GPU
  time on s18 against a floor near 280 with the IC; and B in G2's share in a proof, 44 ms
  for a seventh of it). `G2_WEIGHT` 8 (`msm.rs:70`) makes an accumulation piece
  `2^20 / (8 x 64)` = 2,048 threads (`msm.rs:739`), each a chain of 64 G2 madds: 64 x 174
  us = 11.2 ms for 131,072 additions, 11.7 M/s against the chain probe's 46.
- **The Metal public key scale at 2^16, 1.8 to 3.1x a call** (147 ms against 47 and 86 at
  the best split). `CPU_TASK` 4,096 (`ceremony.rs:906`, used at `:444`): the CPU's share is
  2 to 4 tasks, each one thread's 4,096 ladders, 4,096 x 36 us.
- **The H hash, 3.9x, 26 ms a command.** The probe's segment holds the csHash of its 25.2
  MB, serial BLAKE2b at 1.0 GB/s (25 ms), on top of 9 ms of differences; `setup.rs:87`
  (`H_CHUNK` 2^14) feeds it chunk by chunk. In the command the hash is on its own thread,
  so the real headroom is smaller than the ratio says.
- **The gather on Metal, 3.5x, 0.9 ms.** One thread a constraint row (`stages.rs:240`),
  so the dispatch lasts as long as its longest row at 1.0 us a chained Fr mul; the rate
  (0.79 G/s) is a sixth of the chain probe's. Not worth a lane.
- **The CPU's witness MSMs against (b), 4.6x, 263 ms a proof.** `bls_cpu.rs:592-611` hands
  `msm_view_on` the witness as it is; the grouping exists only in
  `metal/src/bls12_381/backend.rs`.
- **Small keys' composes** (js_1x1_d8: B2 0.2 s for 12,602 terms, 62 ms at the floor):
  `TERMS_PER_TASK` 4,096 (`bls.rs:1246`), below.

## The measuring lanes' leads

1. **Metal prove: 120.7 ms of GPU time shipped, 105.2 with the profile's cuts. Confirmed,
   sized, cause found by reading and consistent with all three observations.** 15.5 ms of
   GPU time and 14.8 of the proof (11.5%) at 2^18, 5.4 and 5.8 (7.8%) at 2^17. An
   accumulation is cut into pieces by the room left in the open buffer (`msm.rs:739`,
   `room()` at `:409`), so a piece that follows other work is short. Replaying the charges:
   at 2^18 shipped the witness accumulation is three pieces (about 8,700, 16,384 and 1,900
   threads) and H's six (the first about 2,600); under the profile they are two and five.
   At 2^17 shipped has six pieces and the profile five. With only the merge and reduce cuts,
   2^17 has five pieces (the profile's time, 67.7) and 2^18 still nine (127.0, unchanged):
   what the note measured. A piece is 64 chained steps, so it cannot take under 2.9 ms
   (madd) or 4.1 (add) however few threads it has, and measured dispatches run 1.5 to 1.75x
   that: an extra short piece costs 3.4 to 6 ms net. That is 7 to 12 of the 15.5 ms at 2^18
   and 3.4 to 6 of the 5.4 at 2^17; the rest is not derived. Fix to try: equal pieces (the
   total over `ceil(total / budget)`), no profile flag. The same reading says pieces of
   2^14 threads hold H at 126 M/s where the whole GPU does 177 (item 21). A side finding:
   the witness plan's weight is `1 * 3 / 2` in integers, so 1 and not 1.5 (`msm.rs:715-719`),
   and its buffers hold 2^20 full additions, 14 ms and not the 10 the comment intends.
2. **CPU MSM, 326 to 455 thread-ns an insert against a 180 ns kernel. Mostly accounting;
   the real gap is 1.28x.** Thread-ns counts 12 threads where the pool is worth 9.4 (x 0.78:
   255 to 356). The running sum adds 25 to 68 ns an insert (207 for H+L at 2^18, 248 for A
   at 2^17 by the trace's counts). What is left, 1.28x joined and 1.29 to 1.55x alone, is
   whole (window, range) tasks on an 8 + 4 pool (`mod.rs:600-611`: 9 to 20 tasks an MSM,
   an E core holds one 2.9x as long) and the pool's true worth; at a pool of 8.0 the joined
   MSMs are 1.09x. G2 is the same: 1,117 x 0.78 = 871 against 636 by the trace's counts,
   1.37x. No kernel headroom is hiding here.
3. **A and L at c 15 with one range against c 13 with two. Not a plan problem.** By
   operation count the two plans are equal for A at 2^17 (288.9 ms-thread as planned, 288
   at c 13 with two ranges), and every plan in the trace is within 4% of its best. The 1.60x
   for 2.2x the inserts is the 2^17 plan's 9 tasks on 12 threads: its wall is one task that
   started on an E core (`288.9 / 9` = 32 ms a task, 46.4 measured, 30.7 at the floor),
   where the 2^18 plan's 20 tasks pack. It is an artefact of timing the MSM alone; joined
   (38 tasks at 2^17) it mostly goes. `BUCKET_WEIGHT` 2 (`mod.rs:460`) is the x86 IFMA
   figure; here a bucket is 658 ns against a 180 ns insert, 3.7 (G2 4.1). Correcting it
   moves B1 and B2 at 2^18 to c 13 for 4%. Worth more than the weight: tasks no coarser
   than a 24th of the MSM.
4. **Metal's steering moving B in G2 to the GPU. Confirmed as a loss; pin it.** `steer`
   (`backend.rs:991-997`) moves the share by 300 permille of the relative gap in finish
   times and knows nothing of the exchange rate. The GPU does G2 at 2.5x the pool (46 M/s
   against 18.5) and G1 at 3.4x, so G2 is the work to leave on the CPU, and the device's G2
   pieces are latency bound on top (above). At the 2^17 pass the CPU was 6.6 ms behind
   (74.6 against 68): the best share is 17 permille and saves 1.3 ms; it went to 145 and
   cost 28 (68 to 96 ms, 41%). On a quiet machine the CPU finishes 22 to 34 ms early and the
   share stays 0, so the cost today is under load only. At floor (b) the CPU's side is the
   fuller one and what should move to it is G1 work, never G2 to the device.
5. **B2 compose on Metal 1.6 to 1.8x slower than the CPU, and the 16,384 budget's parity.
   Confirmed and sized: the largest item in this note.** Cause as in the over-3x list. At
   the rates measured today a split by rate gives s18's B2 2,560 ms (5,830 today, 3,563 on
   the CPU alone): 3.3 s, 27% of setup, and as much again in the exact check. The 16,384
   budget is the same latency effect seen from the other side (a 60 ms buffer of 8,192
   threads, 7.8 us a product): parity at the fixed share, 2,180 ms with the split by rate.
   Do not ship it: 60 to 70 ms buffers are inside the range that was killed. The (b) form is
   a product cut in time, wide and short buffers.
6. **A compose task of 4,096 terms under-filling the pool. Confirmed; matters only below
   2^15.** At 2^18 a section is 71 to 441 tasks. At 2^16 js16's A (18 tasks) pays 12%, 13
   ms. At js_1x1_d8 a section is 3 to 12 tasks and B2's 4 tasks are 4 x 4,096 x 46 us =
   190 ms each on one thread against 62 ms for the section at the floor: a third of a 378
   ms setup. Fix: `TERMS_PER_TASK` (`bls.rs:1246`) no larger than a 48th of the section's
   terms, floor 256.
7. **The Metal public key scale flat at 147 ms at 2^16. Confirmed.** Cause in the over-3x
   list. With the pool's share in tasks of 256 (as `secret.rs:57` has it) and the split by
   rate, js16's two calls are 47 and 86 ms against 148 and 156: 170 ms, 45% of js16's
   beacon. At 2^18 the same split is 120 ms (12%) better than the fixed 200 permille.
8. **s18's A compose 2.5 s in the command against 1.83 alone. Not resolved; narrowed.** It
   is the only section where a slot of 2^17 terms or more (wire ONE, 240,001 terms, to a
   CPU multiexp of nine 3 MiB window tasks) runs inside a ladder task beside 175 others
   (`bls.rs:1761-1766`): the IC has the slot without the ladders and matches, B1 has the
   ladders without the slot and matches, Metal sends the slot to the device and matches,
   s16's slot is 60,001 terms and matches. A pool asleep for 42% of its samples means fewer
   than 12 runnable tasks for half a second, which a tail of a few long window tasks would
   give. Hypothesis only. Test: compose slot ONE before the `par_iter`, and take ten
   samples of the stage. 0.65 s, 6% of s18's setup and exact check.
9. **C compose on Metal cannot share a sum's doublings. True, and not why it loses.** A
   device product is 2.11 us whatever its sum; the CPU's term is 1.60 at js18's 12.8 terms
   a sum. With the fixed 200 permille the device's 80% bounds the section (2,744 against
   2,350 on the CPU alone). Split by rate, the same two kernels give js18's C 1,381 ms and
   at the roofs 1,200: 0.51 of the CPU alone. Sharing on the device (a thread a sum of up
   to 4 terms: 33 doublings and 73 additions a term, 0.84 us at the whole-GPU rates against
   1.36) is a (b) option worth 38% of the device's side; it quadruples a thread's chain, so
   it needs the cut in time first.

## What the floors say to do, in order

1. Split the public device paths by rate: the secret key scale's two-clock scheme (the
   pool from the front in small tasks, the device from the back, `secret.rs:20`) for
   `mul_sums` and `apply_key`. No kernel changes. 5.8 s of s18's setup (48%), as much of
   the exact check, 1.3 s of the random check, 120 ms of the beacon, and the 2^16 flat 147
   ms goes with it.
2. Cut the accumulation into equal pieces (lead 1): 14.8 ms, 11.5% of a Metal proof. Then
   widen the pieces (every thread in each dispatch, entries cut in time): up to 23 ms more
   on H and 14 on the witness plan with affine pre-sums.
3. Port the witness grouping to `BlsCpuBackend`: up to 263 ms of a 498 ms CPU proof on
   these circuits. Count members a value on a production witness first (assumption 11).
4. Find A's 0.65 s (lead 8): one experiment.
5. Pin the G2 share at 0 or bound `steer` by the exchange rate (lead 4). Free.
6. The device's G2 kernels, cut in time: B2's product (3.98 us at the whole-GPU rate
   against 11.7) and the G2 accumulation pieces. After 1, this is the next 0.6 s of setup.
7. Task sizes: compose tasks by section size (lead 6), MSM tasks a 24th of the MSM (leads 2
   and 3). The second is the only route to the CPU proof's 99 ms of (a) headroom, and it is
   worth only what the E cores are.
8. Leave the CPU ladders, fills and key scales alone.

## Intrinsics still missing

- The pool on a quiet machine: `bls_intrinsics` with `BEST=1`, and the fill and ladder
  probes on 12 threads. Settles assumption 1, which every CPU floor scales with (8.2 to
  9.4, 15%).
- Device rates between one SIMD group and 2^14 threads (2^8 to 2^13), for G1 and G2: the
  widths the product buffers and the short pieces run at.
- A device product's kernel cut in time: state load and store a dispatch, and whether
  2^16 threads of a G2 product hold the 2^16 chain rates (assumption 6, which (b) on Metal
  rests on).
- Fr add on the device; GLV split and scan a scalar on the CPU; the host's grouping, plans
  and scrub apart.
- The longest constraint row of the js circuits (the gather's chain).
- Members a value, and terms a base, on a production witness and r1cs.
- The random check's combine in the command, apart from its reduce, on both backends.

## Smaller sizes

A proof at 2^17 is in the tables above: CPU 277.1 against 203 (a) and 112 (b); Metal 73.9
against 50.6 and 33.6. The commands at 2^16, s, measured / (a) / (b), from the same per-unit
figures (the Lagrange read 65.8 ms, a subgroup check 171 ns a G1 point and 482 a G2 one,
the composes of the tables above):

| command | js16 cpu | s16 cpu | js16 metal | s16 metal |
|---|---|---|---|---|
| groth16 setup | 1.445 / 1.17 / 1.07 | 2.798 / 2.25 / 1.90 | 1.785 / 0.78 / 0.66 | 3.077 / 1.34 / 1.06 |
| zkey contribute | 0.564 / 0.50 / 0.50 | 0.706 / 0.62 / 0.62 | 0.310 / 0.20 / 0.17 | 0.354 / 0.23 / 0.20 |
| zkey beacon | 0.465 / 0.42 / 0.42 | 0.576 / 0.52 / 0.52 | 0.377 / 0.19 / 0.16 | 0.396 / 0.23 / 0.18 |
| zkey verify, exact | 1.580 / 1.25 / 1.14 | 2.954 / 2.33 / 1.97 | 1.931 / 0.85 / 0.73 | 3.242 / 1.42 / 1.13 |
| zkey verify, random | 1.065 / 0.87 / 0.77 | 1.395 / 1.08 / 0.92 | 1.216 / 0.57 / 0.50 | 1.373 / 0.69 / 0.59 |

The order of the ranking is the same at 2^16, with one addition: the Metal beacon's flat 147
ms (lead 7) is its largest item there, 170 of 377 ms. Below 2^15 the engine's 26 ms and the
compose task size (lead 6) lead.
