# Every command on the M2 Max, both curves, CPU and Metal: end to end, traces, segments, floors and a ranking, 2026-12-20

Phases 0, 1 and 3 of the intrinsic workflow, round 2, over the whole of snarkrs: proving,
phase 2 (`groth16 setup`, `zkey contribute`, `zkey beacon`, `zkey verify r1cs` exact and
`--check=random`) and phase 1 (`powersoftau contribute`, `beacon`, `prepare phase2`,
`verify`), on BN254 and BLS12-381, `--backend cpu` and `--backend metal`, with one row for
native wgpu. Measurement only: nothing optimised, no source changed, no probe added. Source
and binary are main at `e0b32638` (`cargo build --release -p snarkrs --features metal`, one
binary for every number). It reuses the floors of `bls-floors-m2max-2026-12-19.md` and the
intrinsics of `bls-prove-m2max-2026-12-18.md` and `bls-phase2-m2max-2026-12-18.md`, and
compares phase 1 and phase 2 on BN254 with `ceremony-metal.md` (September, binary `693ac58`).

Machine: Apple M2 Max, 8 performance cores and 4 efficiency cores, 96 GiB, 38-core GPU,
macOS 27.3 (26C62), rustc 1.99.1, release profile, rayon pool 12. Files in the page cache.

The Mac was shared. Local time 16:10 to 17:25. The one-minute load average was 3 to 9
before a block started and 6 to 24 while our own twelve threads ran; another session's
`zig` builds came and went, and the two power-19 runs saw 19 to 47. Every table says its
load. GPU times (a command buffer's `GPUEndTime - GPUStartTime`) and one-thread CPU numbers
do not move with it; whole-pool CPU numbers are upper bounds on a quiet machine.

Checks, each before its time was kept:

- Proving: `bench` verifies every proof, and snarkjs accepted the first proof of every
  variant, mode and round (72 of 72).
- `groth16 setup`: Metal's key `cmp`-equal to the CPU's, every round, every input.
- `zkey contribute`, `zkey beacon`: each backend's chain (contribution, then beacon) passes
  `zkey verify r1cs` exact and `--check=random` in the same round (ZKey Ok, 124 of 124);
  Metal's beacon on the CPU's contribution is `cmp`-equal to the CPU's beacon.
- `powersoftau prepare phase2`: Metal's file `cmp`-equal to the CPU's, every round.
- `powersoftau contribute`, `beacon`: each backend's chain passes `powersoftau verify`
  (Powers of Tau Ok, 28 of 28), the CPU's after `prepare` as well.

## Result

Where the time is, largest first, with how often it is paid:

1. **`powersoftau prepare phase2` on BLS12-381 with Metal: 38.2 s at power 17 and 199 s at
   power 19, against 42.9 and 242 on the CPU.** BN254's Metal does the same command in 8.9
   and 43.7 s. The device runs a G2 butterfly in 12.5 us where the pool alone runs it in
   5.5, takes the top G2 blocks anyway, and the four sections run one after another. With
   today's kernels and the two sides given what each is faster at, power 17 is about 17 s;
   with the pass cut in time as `9eb8cc9e` cut the products, about 12. Once an ecosystem,
   but it is the slowest command there is and it doubles a power.
2. **A BLS12-381 proof on native wgpu is 190.9 ms where Metal's is 95.2 on the same GPU**
   (js_16x16_d32). 96 ms a proof, and the shader text is the browser's.
3. **BN254's setup and exact verify never reach the device**: setup on `--backend metal`
   is 1 to 4% slower than the CPU on every circuit here (one command buffer of 1.9 ms in a
   1.87 s setup). BLS12-381's Metal setup is 0.74 of its CPU's since it sends its ladders
   to the device. About 1.2 s a setup at 2^18 on the js circuit and about 4 s on
   `prod_large_O2`.
4. **BN254's contributions are the CPU's constant-time ladder on either backend**: `zkey
   contribute` 4.87 s at 2^20, `powersoftau contribute` 10.0 s at power 19, where BLS12-381
   with its secret kernel on the device is 0.36 to 0.41 of its CPU at 2^17 and 2^18.
5. **BN254's group FFT on Metal holds the GPU 112 ms a command buffer at power 17 (median)
   and up to 222**, and macOS killed one for "Impacting Interactivity" in 3 of 4 prepares at power 17
   (4 kills) and at least 3 times in the one at power 19. Every run retried and wrote the
   right file; a prepare with a kill took 9.5 to 10.9 s against 8.9 without.
6. A BLS12-381 proof: CPU 248.5 ms against a floor of 195, Metal 95.2 against 54.5.

BLS12-381's phase 2 on Metal, the top of the 12-19 ranking, is now at that note's floor (a):
setup 2.85 s on js18 (was 6.87, floor (a) 2.85) and 5.94 on s18 (was 11.95, floor 5.15).

## Phase 0. End to end

### Proving

`snarkrs bench --mode both --reps 15 --snarkjs`, three rounds a cell, CPU cells then Metal
cells in a round. Warm: median of the three rounds' medians / p25 / min over the 45 proofs.
Cold in process (parse, prepare and prove a rep): the same over reps 2 to 15, then the
median first rep. Load 3 to 9 before a cell. ms.

| circuit | domain | cpu warm | cpu cold, first | metal warm | metal cold, first |
|---|---|---|---|---|---|
| BN254 js_8x8_d32 | 2^17 | 75.9 / 75.0 / 73.1 | 84.7, 97 | 28.1 / 25.6 / 23.1 | 46.7, 80 |
| BN254 js_16x16_d32 | 2^18 | 129.3 / 128.2 / 125.3 | 146.7, 152 | 40.5 / 37.1 / 35.7 | 74.0, 107 |
| BN254 keccak256 | 2^18 | 91.8 / 90.3 / 88.9 | 108.3, 126 | 26.3 / 25.8 / 25.4 | 62.6, 90 |
| BN254 rsa2048 | 2^18 | 94.6 / 94.2 / 93.0 | 115.2, 119 | 28.8 / 28.5 / 27.8 | 67.3, 95 |
| BLS12-381 js_8x8_d32 | 2^17 | 142.1 / 137.4 / 132.7 | 157.4, 165 | 58.0 / 57.8 / 57.0 | 86.1, 124 |
| BLS12-381 js_16x16_d32 | 2^18 | 248.5 / 242.7 / 232.9 | 276.0, 314 | 95.2 / 94.7 / 93.4 | 142.5, 187 |

Native wgpu on Metal, BLS12-381, B in G2 on the CPU pool (`bls_wgpu_ab`, 5 rounds of 3
warm proofs, load 13): js_16x16_d32 190.9 / 186.2 / 181.8, js_8x8_d32 117.7 / 117.2 / 114.4.

Stage medians of the warm proofs, ms (Metal's stages overlap, so they do not add):

| circuit | backend | gather | ntt | pointwise | msm | prepare (cold only) |
|---|---|---|---|---|---|---|
| BN254 js_16x16_d32 | cpu | 2.2 | 27.2 | 0.5 | 99.3 | 17.0 |
| BN254 keccak256 | cpu | 0.9 | 27.2 | 0.5 | 61.9 | 17.3 |
| BN254 rsa2048 | cpu | 1.0 | 27.1 | 0.5 | 66.0 | 19.1 |
| BN254 js_8x8_d32 | cpu | 1.4 | 13.4 | 0.3 | 60.3 | 9.8 |
| BLS12-381 js_16x16_d32 | cpu | 3.0 | 33.5 | 0.7 | 210.0 | 27.5 |
| BLS12-381 js_8x8_d32 | cpu | 1.6 | 16.3 | 0.5 | 123.4 | 15.5 |
| BN254 js_16x16_d32 | metal | 0.2 | 18.7 | in ntt | 19.8 | 28.8 |
| BLS12-381 js_16x16_d32 | metal | 0.5 | in msm | in msm | 94.1 | 41.3 |

### Phase 2

A round runs setup, contribute, beacon, verify exact and verify random, each on the CPU
and then on Metal. Five rounds (three on the production builds). Seconds, median / p25 /
min. js17 is js_8x8_d32, js18 js_16x16_d32, s18 the synthetic 240,000 constraint circuit of
the 12-18 note. BN254 reads `ppot_0080_18.ptau`, BLS12-381 `bls12381_local_18.ptau`. Load
6 to 13 on BN254, 11 to 22 on BLS12-381.

| command | backend | BN254 js17 | BN254 js18 | BLS js17 | BLS js18 | BLS s18 |
|---|---|---|---|---|---|---|
| groth16 setup | cpu | 0.960 / 0.930 / 0.912 | 1.805 / 1.795 / 1.786 | 2.005 / 1.974 / 1.968 | 3.855 / 3.837 / 3.813 | 10.356 / 10.252 / 10.191 |
| | metal | 0.978 / 0.971 / 0.965 | 1.870 / 1.838 / 1.821 | 1.490 / 1.484 / 1.483 | 2.850 / 2.847 / 2.840 | 5.943 / 5.832 / 5.789 |
| zkey contribute | cpu | 0.567 / 0.564 / 0.555 | 1.107 / 1.096 / 1.087 | 1.118 / 1.090 / 1.072 | 2.121 / 2.120 / 2.091 | 2.652 / 2.649 / 2.613 |
| | metal | 0.603 / 0.592 / 0.587 | 1.133 / 1.121 / 1.107 | 0.456 / 0.449 / 0.444 | 0.826 / 0.812 / 0.805 | 1.025 / 1.008 / 1.005 |
| zkey beacon | cpu | 0.491 / 0.490 / 0.482 | 0.894 / 0.884 / 0.882 | 0.911 / 0.891 / 0.890 | 1.742 / 1.733 / 1.731 | 2.187 / 2.183 / 2.133 |
| | metal | 0.244 / 0.242 / 0.241 | 0.430 / 0.427 / 0.425 | 0.377 / 0.372 / 0.362 | 0.634 / 0.622 / 0.614 | 0.756 / 0.755 / 0.743 |
| zkey verify r1cs, exact | cpu | 1.038 / 1.012 / 1.010 | 1.928 / 1.922 / 1.917 | 2.219 / 2.217 / 2.189 | 4.211 / 4.197 / 4.195 | 10.668 / 10.594 / 10.551 |
| | metal | 1.056 / 1.049 / 1.045 | 2.031 / 1.994 / 1.971 | 1.721 / 1.670 / 1.662 | 3.151 / 3.133 / 3.132 | 6.313 / 6.260 / 6.241 |
| zkey verify r1cs, random | cpu | 0.763 / 0.758 / 0.754 | 1.440 / 1.431 / 1.428 | 1.690 / 1.639 / 1.637 | 3.147 / 3.136 / 3.129 | 4.738 / 4.735 / 4.697 |
| | metal | 0.770 / 0.748 / 0.746 | 1.386 / 1.385 / 1.378 | 1.348 / 1.343 / 1.326 | 2.459 / 2.453 / 2.412 | 3.158 / 3.154 / 3.138 |

The two large production builds on BN254 (`ppot_0080_20.ptau`, 3 rounds, load 9 to 24),
median / min:

| command | prod_large_O1 (2^20) cpu | metal | prod_large_O2 (2^18) cpu | metal |
|---|---|---|---|---|
| groth16 setup | 1.242 / 1.221 | 1.258 / 1.253 | 7.081 / 7.034 | 7.182 / 7.093 |
| zkey contribute | 4.867 / 4.821 | 5.154 / 4.902 | 1.487 / 1.481 | 1.560 / 1.554 |
| zkey beacon | 3.895 / 3.836 | 1.544 / 1.541 | 1.240 / 1.220 | 0.531 / 0.530 |
| zkey verify r1cs, exact | 1.786 / 1.777 | 1.828 / 1.792 | 6.934 / 6.697 | 6.812 / 6.803 |
| zkey verify r1cs, random | 2.217 / 2.166 | 2.062 / 2.049 | 2.566 / 2.495 | 2.436 / 2.397 |

### Phase 1

A round: `new`, then contribute, beacon and prepare on each backend, then `verify` of
Metal's unprepared chain and of the CPU's prepared file. Powers 15 and 17 three rounds,
median / min; power 19 one round, at load 19 to 47 (BN254) and 27 to 35 (BLS12-381), so its
CPU cells are upper bounds. Seconds. Load 9 to 24 at powers 15 and 17.

| command | backend | BN254 p15 | BN254 p17 | BN254 p19 | BLS p15 | BLS p17 | BLS p19 |
|---|---|---|---|---|---|---|---|
| contribute | cpu | 0.596 / 0.585 | 2.310 / 2.263 | 9.99 | 1.167 / 1.128 | 4.958 / 4.559 | 28.21 |
| | metal | 0.616 / 0.589 | 2.394 / 2.266 | 8.50 | 0.525 / 0.492 | 1.790 / 1.692 | 7.62 |
| beacon | cpu | 0.486 / 0.484 | 1.811 / 1.757 | 6.52 | 0.998 / 0.936 | 3.859 / 3.747 | 19.10 |
| | metal | 0.317 / 0.312 | 1.078 / 1.022 | 4.06 | 0.539 / 0.512 | 1.908 / 1.703 | 6.65 |
| prepare phase2 | cpu | 6.061 / 6.028 | 27.853 / 25.608 | 168.2 | 9.150 / 9.133 | 48.809 / 42.914 | 242.1 |
| | metal | 2.250 / 2.223 | 10.322 / 8.911 | 43.7 | 8.142 / 8.079 | 41.185 / 38.199 | 199.2 |
| verify, unprepared | cpu | 0.092 / 0.090 | 0.281 / 0.248 | 2.96 | 0.183 / 0.182 | 0.578 / 0.574 | 2.18 |
| verify, prepared | cpu | 0.340 / 0.330 | 0.990 / 0.956 | 8.56 | 0.888 / 0.864 | 3.114 / 2.679 | 8.76 |

BN254's `contribute --backend metal` is the CPU's ladder (the device is opened and left
idle), so its row is the CPU's with the open on top. `verify` has no backend.

### Against `ceremony-metal.md` (September, `693ac58`), BN254

Seconds, cpu / metal. September's are medians of 3 on a quiet box; today's medians.

| command | input | September | today | cpu | metal |
|---|---|---|---|---|---|
| ptau prepare | power 15 | 22.62 / 5.79 | 6.06 / 2.25 | 3.7x | 2.6x |
| ptau prepare | power 17 | 100.07 / 17.85 | 27.85 / 10.32 (8.91 with no kill) | 3.6x | 1.7x (2.0x) |
| ptau contribute | power 19 | 36.90 / 5.59 | 9.99 / 8.50 | 3.7x | 0.66x |
| ptau beacon | power 19 | 36.98 / 5.57 | 6.52 / 4.06 | 5.7x | 1.4x |
| setup | prod_large_O1, 2^20 | 17.36 / 17.14 | 1.242 / 1.258 | 14x | 14x |
| setup | prod_large_O2, 2^18 | 52.40 / 137.14 | 7.081 / 7.182 | 7.4x | 19x |
| zkey contribute | prod_large_O1 | 16.35 / 1.80 | 4.867 / 5.154 | 3.4x | 0.35x |
| zkey beacon | prod_large_O1 | 16.29 / 1.80 | 3.895 / 1.544 | 4.2x | 1.2x |
| zkey contribute | prod_large_O2 | 5.10 / 0.60 | 1.487 / 1.560 | 3.4x | 0.38x |
| zkey beacon | prod_large_O2 | 5.12 / 0.60 | 1.240 / 0.531 | 4.1x | 1.1x |

What moved:

- **The CPU moved, the device did not.** Every CPU ladder is 3.4 to 5.7x September's (GLV,
  the batched affine ladder, merges); the device's kernels are September's GLV ones. Metal
  over CPU fell from 6.6x to 1.6x on `ptau beacon`, from 9.1x to 2.5x on `zkey beacon` and
  from 5.6x to 2.7x (3.1x with no kill) on `prepare` at power 17.
- **Setup stopped being a device question on BN254.** September's 2.6x loss on the `--O2`
  build is gone because the terms no longer go to the device at all: after the merges of
  `005e78b9` and `773fc79c` nothing on these keys reaches its 256-term floor.
- **Both contributions got slower on Metal, on purpose**: a private scalar is no longer
  handed to the variable-time device kernel. 0.35 to 0.66x of September's Metal.
- `zkey verify r1cs` was pinned to the CPU in September; it takes `--backend` now, and on
  BN254 that changes little: the CPU's time over Metal's is 0.95 to 1.02 on the exact
  check and 0.99 to 1.08 on the random one, whose combine multiexps do reach the device.

## Phase 1. Traces

Counts from `ceremony_trace` (BN254), `bls_ceremony_trace counts` and `phase2` (BLS12-381),
`cpu_trace` and `msm_shape`, and the 12-18 notes' traces, which still hold; the submission
shapes from `G16_METAL_CB_TIMES=1`.

**prove**, js_16x16_d32, n = 2^18, 140,824 wires: gather over 739,922 coefficients (A
286,413 and B 431,925 Fr multiplies, C fused); three pipelines of inverse transform, coset
shift and transform, 36 passes of 131,072 butterflies each (4.72 M) and 262,144 scalings, 8
MiB a vector; 262,144 pointwise multiplies; H's MSM, 262,144 full scalars; four witness
MSMs over 138,292 scalars that are not 0 or 1 (216 ones, 2,316 zeros) in 23,994 values, so
grouped on every backend; assemble. keccak256 and rsa2048 have 0 and 5,254 such scalars: a
proof of theirs is H and the transforms. Metal BN254: 6 command buffers a proof (gather,
three of transforms, two MSM batches) and B in G2 on a CPU pool beside. Metal BLS12-381: 17
buffers shipped, 24 under the profile.

**groth16 setup**, js18: r1cs walk; read of four Lagrange blocks of 2^18 (BLS12-381: with
the subgroup checks); IC 35 slots of 55,357 terms; C 140,789 slots of 1,814,506 terms; A
140,824 of 296,489; B1 and B2 140,824 of 443,433; of the 1,472,360 terms
`ceremony_trace` counts as single multiplications, 638,675 are units and 833,685 full width (its slot classes are the
ones before `005e78b9`'s merges); H's
262,144 points; csHash (serial BLAKE2b) over sections 3 and 5 to 8; write (125 MB on
BLS12-381). BN254 Metal: one multiexp buffer. BLS12-381 Metal: C 77 buffers, A 12, B1 12,
B2 20, none over 29 ms, the pool taking 622,435 of C's terms from the other end.

**zkey contribute / beacon**: sections 8 (140,789 points) and 9 (262,144), one ladder a
point, and delta in G2. BN254 Metal's beacon: 2 buffers of 214 and 122 ms.

**zkey verify r1cs**: setup's composes again (exact: all five, compared byte for byte;
random: IC and C), the L check (subgroup check and two 32-bit MSMs over section 8), the H
check (an MSM below lambda over 2^18 differences, a coset transform, a full-width MSM over
section 9); random adds three full-width MSMs over the Lagrange blocks and three 128-bit
ones over A, B1 and B2.

**powersoftau contribute / beacon** at power P, n = 2^P: 4n - 1 G1 ladders and n + 1 G2
ones (524,287 and 131,073 at power 17), in key scale calls of 16 response chunks; the
response hash over the compressed points and the next challenge over the uncompressed ones,
both serial BLAKE2b in line. BN254 Metal's beacon: a 2^18 point chunk is one buffer (ladder
and batch-to-affine prefix), 4 at power 17 of 221 to 363 ms. BLS12-381 Metal: 78 buffers of
products (median 13.3 ms) and 67 of secret products (18.2).

**powersoftau prepare phase2**: a group inverse FFT of every block 2^0 to 2^P of sections
3, 4 and 5 and to 2^(P+1) of section 2; a block of 2^p is p passes of 2^(p-1) butterflies,
each a ladder. Power 17: 8,650,807 G1 and 2,097,170 G2 ladders (power 15: 1,900,593 and
458,768; power 19: 4.49x power 17). BLS12-381's CPU runs them radix 4 as 6,553,606 G1 sums
of 10,747,912 terms and 1,572,866 G2 sums, 8,311 M and 2,658 M model Fq multiplies. BN254
Metal: blocks from 2^12 on the device, co-scheduled, a buffer up to 2^18 G1 or 2^16 G2
ladders: 86 buffers at power 17. BLS12-381 Metal: blocks one at a time, a buffer 8,192 G1
or 4,096 G2 butterflies of one pass: 1,296 buffers at power 17, median 18.6 ms, p90 51.5,
with the small blocks on the pool beside, and the sections one after another.

**powersoftau verify**: per section two MSMs of 32-bit scalars a 2^16 chunk and the
next-challenge hash; on a prepared file, per block a scalar NTT, two 32-bit MSMs over the
raw powers and two full-width ones over the Lagrange points, with their subgroup check on
BLS12-381; about 13 pairings.

## Phase 3. Segments

### Proving, ms

CPU, each MSM alone over the pool (`msm_shape` at load 13, `bls_cpu_trace segments` at load
15, 7 rounds), and the transforms (`pipeline_cost`, `bls_cpu_trace ntt`):

| segment | BN254 2^17 | BN254 2^18 | BLS 2^17 | BLS 2^18 | 2^18 over 2^17 |
|---|---|---|---|---|---|
| H MSM | 34.3 | 58.3 | 77.9 | 141.5 | 1.70, 1.82 |
| four witness MSMs, grouped, with the grouping (BN254 joined, BLS12-381 each alone, summed) | 30.8 | 46.2 | 72.8 | 101.3 | 1.50, 1.39 |
| the same, plain | 83.6 | 151.8 | 193.4 | 353.8 | |
| three pipelines | 14.2 to 14.7 | 28.7 to 29.8 | 18.5 to 19.1 | 35.4 to 36.5 | 2.0, 1.9 |
| one pipeline, 12 threads | 5.6 | 10.6 to 10.8 | 7.2 | 12.8 | |
| one pipeline, 1 thread | 36.3 | 76.7 (16.26 ns a butterfly) | | | |
| H through its shifted table (opt-in) | | | 58.7 | 111.6 (360 MiB, 1.72 s to build) | |

keccak256 and rsa2048: H 59.8 and 60.0, the four witness MSMs 6.3 and 12.1.

Metal, BLS12-381, GPU ms a proof (`bls_metal_trace segments`, 4 rounds of 5, load 15); the
profile's proof is the shipped one (95.1 and 95.4), so the 15.5 ms the 12-18 note's cuts
cost are gone:

| segment | 2^17 | 2^18 | 12-18 note, 2^18 | floor (a) / (b), 12-19 note |
|---|---|---|---|---|
| gather | 0.77 | 1.27 | 1.24 | 0.35 |
| transforms | 2.37 | 4.80 | 4.86 | 4.0 |
| witness pre-sum, digits | 1.57 | 3.33 | 3.33 | 2.96 / 2.44 |
| witness accumulate | 13.63 | 21.67 | 23.58 | 19.3 / 9.7 |
| witness merge, reduce | 6.38 | 7.53 | 7.59 | 5.2 / 4.7 |
| ones sums | 1.50 | 1.77 | 1.77 | 1.71 / 0 |
| H digits, accumulate | 20.05 | 37.88 | 51.99 | 39.5 / 28.3 |
| H merge, reduce | 6.37 | 10.50 | 10.67 | 6.6 |
| GPU, sum | 52.6 | 88.8 | 105.0 | 79.6 / 56.1 |
| submission, host | 54.5 | 90.6 | | |
| CPU B in G2 beside | 36.0 | 54.2 | 73.0 | 43.5 / 34.1 |
| grouping, plans, scratch, scrub | 2.3 | 3.3 | | |
| prove | 57.6 | 95.1 | 128.5 | 82.6 / 54.5 |

Metal, BN254, one warm proof's buffers under `G16_METAL_CB_TIMES=1` (load 13): 2^18, gather
1.4, transforms 1.8, 1.7 and 9.2, MSM batches 12.3 and 16.8, 43 ms of GPU in a 44 ms proof,
the pool's grouped B in G2 38.0 to 41.5 ms and done between 17 ms before the GPU and 0.2
after; 2^17, 0.8, 7.0, 16.6, 24.4 ms of GPU in a 30 ms proof, the pool 23.7 to 26.9. The two
sides finish together: neither alone is the proof.

What does not track n, as twice the 2^17 proof less the 2^18 one: BN254 CPU 22.5 ms,
Metal 15.7; BLS12-381 CPU 35.7, Metal 20.8. On Metal that is the chains whose length is
their time (reduces, merges, ones sums: 4.5 + 1.9 + 1.5 + 4.9 + 1.5 = 14.3 ms at 2^17
against 19.8 at 2^18) and the host.

### Phase 2, ms

BN254 CPU setup in process (`setup_stages`, 3 runs, load 7 to 20, median):

| stage | js17 | js18 | 2x |
|---|---|---|---|
| process_constraints | 9.2 | 18.3 | 2.0 |
| compose IC | 3.4 | 5.3 | 1.6 |
| H points, H hash | 8.9, 21.0 | 17.7, 34.9 | 2.0, 1.7 |
| compose C | 509 | 1,110 | 2.2 |
| compose A | 113 | 227 | 2.0 |
| compose B1 | 115 | 221 | 1.9 |
| compose B2 | 221 | 426 | 1.9 |

On `--backend metal` the same, on the CPU: setup's one command buffer is 1.9 ms.

BLS12-381 (`bls_ceremony_trace phase2` and `bls_cer_phase2 segments`, 3 repeats, load 15
to 19), CPU alone / Metal's wall / its GPU sum:

| segment | js17 | js18 | 12-18 note, js18, cpu / metal |
|---|---|---|---|
| Lagrange read | 164 | 296 | 286 |
| IC compose | 4.9 / 7.7 / 2.1 | 7.6 / 10.5 / 2.2 | 53.2 / 36.1 |
| C compose | 1,014 / 680 / 521 | 2,034 / 1,431 / 1,017 | 2,351 / 2,744 |
| A compose | 196 / 120 / 89 | 398 / 256 / 179 | 384 / 330 |
| B1 compose | 203 / 157 / 71 | 400 / 280 / 166 | 610 / 620 |
| B2 compose | 483 / 344 / 271 | 907 / 653 / 406 | 1,501 / 2,615 |
| public key scale, sections 8 and 9 | 881 / 284 / 251 | 1,754 / 501 / 439 | 1,620 / 598 |
| secret key scale, sections 8 and 9 | 1,078 / 368 / 324 | 2,180 / 746 / 627 | 1,995 / 668 |
| subgroup check before a scale | 48 | 81 | 80 |
| H check (its MSMs, NTT, subgroup check) | 154 | 282 | 283 to 292 |
| L check | 54 | 57 | 58 |
| random: combine, three MSMs | 363 | 788 | |
| random: reduce A, B1, B2 | 170 | 314 | |
| csHash, serial | 34 | 67 | |

The pool's last batch and the device's last buffer end within 3 to 65 ms of each other in
every compose (C on js18: 1,331 and 1,266 ms), so the split the 12-19 note asked for is in.
The CPU's key scales are 4.42 to 4.54 us a point public and 5.39 to 5.55 secret, against
that note's 3.82 and 4.65 at a pool of 9.4: a pool of 8.0 to 8.2, as then.

### Phase 1

BLS12-381 CPU (`bls_ceremony_trace segments`, median of 3, load 10 to 19), ms:

| command | segment | power 15 | power 17 | 4x |
|---|---|---|---|---|
| contribute | key scale | 883 | 3,529 | 4.0 |
| | subgroup check | 64 | 205 | 3.2 |
| | response hash, next-challenge hash (serial) | 9, 19 | 38, 78 | 4.0 |
| | decode, encode, read back, write | 8 | 31 | 3.9 |
| verify, unprepared | 32-bit MSMs | 104 | 409 | 3.9 |
| | hash, decode, encode | 22 | 88 | 4.0 |
| verify, prepared | full-width MSMs over the Lagrange points | 370 | 1,127 | 3.0 |
| | subgroup check of the Lagrange points | 196 | 494 | 2.5 |
| | 32-bit MSMs over the raw powers | 124 | 303 | 2.4 |
| | scalar NTTs | 38 | 77 | 2.0 |
| prepare | section 2 (G1 to 2^(P+1)), blocks side by side | 3,779 | 16,904 | 4.5 |
| | section 3 (G2) | 2,481 | 11,528 | 4.6 |
| | sections 4 and 5 (G1) | 3,594 | 15,825 | 4.4 |
| | top block alone: G1 2^(P+1), G2 2^P | 2,002, 1,325 | 9,145, 6,172 | 4.6, 4.7 |

A butterfly of the top block on the pool: 3.88 us G1 and 5.54 us G2 at power 17 (3.82 and
5.39 at power 15).

Metal, power 17, from the command buffers and `G16_BLS_METAL_PROFILE=1` (load 13 to 19):

| command | curve | buffers | GPU sum, s | median, p90, max a buffer, ms | wall, s |
|---|---|---|---|---|---|
| prepare | BN254 | 86 | 8.62 | 111.7, 144.1, 222.3 | 9.46 (one kill) |
| prepare, power 15 | BN254 | 61 | 2.03 | 22.5, 69.1, 82.1 | 2.24 |
| prepare | BLS12-381 | 1,296 | 35.80 | 18.6, 51.5, 69.2 | 45.2 (profile) |
| prepare, power 15 | BLS12-381 | 258 | 6.52 | 18.6, 51.2, 67.3 | 8.36 |
| beacon | BN254 | 4 + 4 | 0.815 | 221.5, 362.9 | 0.99 |
| beacon | BLS12-381 | 78 | 1.154 | 13.3, 21.7, 29.3 | 1.81 |
| contribute | BLS12-381 | 67 | 1.347 | 18.2, 24.5, 24.8 | 1.68 |

BLS12-381's device transforms at power 17, in the order they ran, ms: section 2, 2^17
2,575 and 2^18 5,392; section 3 (G2), 2^16 6,584 and 2^17 13,927; section 4, 2^16 1,201
and 2^17 2,538; section 5, 1,210 and 2,543. That is 35.97 s of the command, one after
another. A butterfly: G1 2.29 us (5,392 ms over 18 x 131,072), G2 12.50 us (13,927 over 17
x 65,536). The pool alone does the same two G2 blocks in 6,172 + 2,783 = 8.96 s against
the device's 20.51.

BN254 Metal's prepare runs its ladders at the kernel's own rate: 8,650,807 x 0.559 us +
2,097,170 x 1.994 us (the rates in `fft.rs:176`) = 9.02 s against 8.62 s of GPU, and the
process used 5.0 s of CPU in 9.46 s of wall: the pool is idle beside it.

Flat in n: nothing in phase 1 is flat. `verify` grows 2.9 to 3.5x for 4x the points (its
MSM windows widen); the key scales 3.4 to 4.3x; BN254's Metal beacon has about 60 ms that
does not scale and BLS12-381's contribute about 100.

## Floors

Where a floor exists it is the 12-19 note's, (a) today's algorithm at the kernels' roof and
(b) the best known, at a pool worth 9.4 P cores. Elsewhere a first cut from today's
intrinsics (load 13 to 15, so one-thread figures only):

| intrinsic | BN254 | BLS12-381 |
|---|---|---|
| Fq multiply, 8 chains, one thread | 10.9 ns (`cpu_intrinsics`) | 25.4 ns (12-18 note) |
| Fr multiply | 13.8 ns ark, 10.9 raw | 11.7 ns |
| G1, G2 XYZZ mixed addition | 140, 341 ns | 275.5, 862.5 ns |
| Fq inversion | 983 ns | 3,484 ns |
| public G1 ladder, batched, one thread | 18.76 us (`glv_cost`, batch 1024) | 35.82 us (`bls_ladder`) |
| public G2 ladder, batched | 26.99 us | 64.55 us |
| secret G1, G2 ladder | not probed | 44.80, 83.65 us |
| device G1, G2 ladder | 0.559, 1.994 us (`fft.rs:176`, and 8.62 s here) | 1.36, 3.98 us whole GPU (12-19 note); 2.29, 12.50 a butterfly as dispatched |

Phase 1, seconds, power 17:

| command | measured, median / min | floor | arithmetic |
|---|---|---|---|
| BLS prepare, metal | 41.2 / 38.2 | (a) 17, (b) 12 | (a): the pool takes G2, 2,097,153 x 5.54 us = 11.6 s, while the device takes G1 at 2.29 us; after 11.6 s the device has done 5.07 M of 8.65 M and both finish the rest at 1 / (1/2.29 + 1/3.88) = 1.44 us, 5.2 s: 16.8, + 0.5 of checks and writes. (b): G1 on the device at 1.36 us, 11.8 s, the pool's G2 beside |
| BLS prepare, cpu | 48.8 / 42.9 | 36.1 | (8,310.7 M x 30.0 ns + 2,657.9 M x 33.9 ns) / 9.4; 41.4 at a pool of 8.2 |
| BN254 prepare, metal | 10.3 / 8.9 | 6.7 | device 8.6 s and the pool 25.6 s side by side: 1 / (1/8.6 + 1/25.6) = 6.4, + 0.3 |
| BN254 prepare, cpu | 27.9 / 25.6 | 23.3 | (8,650,807 x 18.76 us + 2,097,170 x 26.99 us) / 9.4; 26.7 at 8.2 |
| BN254 contribute, either | 2.31 / 2.26 | about 0.8 | a secret device kernel at 1.3x the beacon's 0.81 s of GPU (BLS12-381's secret over public), beside the pool's 2.2 s: 1 / (1/1.05 + 1/2.2) = 0.71, + 0.1. An estimate: no such kernel exists |
| BLS contribute, metal | 1.79 / 1.69 | 1.35 | G1 524,287 / (1/4.65 + 1/1.75) us = 0.67 s, G2 131,073 / (1/8.90 + 1/6.0) = 0.47, + 0.2 of checks and hashes |
| BLS contribute, cpu | 4.96 / 4.56 | 3.87 | 524,287 x 4.65 us + 131,073 x 8.90 us = 3.60, + 0.27 |
| BN254 beacon, metal | 1.08 / 1.02 | 0.66 | device 0.81 s beside the pool's 1.64: 0.54, + 0.12 |
| BLS beacon, metal | 1.91 / 1.70 | 1.40 | G1 524,287 / (1/3.82 + 1/1.76) us = 0.63, G2 131,073 / (1/6.87 + 1/6.9) = 0.45, + 0.32 |
| BN254 beacon, cpu | 1.81 / 1.76 | 1.50 | (524,287 x 18.76 + 131,073 x 26.99) us / 9.4 = 1.42, + 0.08 |
| BLS verify, prepared | 3.11 / 2.68 | about 2.0 | the full-width MSMs at H's floor a base (97.7 ms a 2^18, G2 2.82x): 0.39 + 0.28 against 1.13; the rest as measured |

Phase 2, seconds:

| command | measured | floor | from |
|---|---|---|---|
| BLS setup, metal, js18 / s18 | 2.85 / 5.94 | (a) 2.85 / 5.15, (b) 2.36 / 4.00 | 12-19 note |
| BLS verify exact, metal | 3.15 / 6.31 | (a) 3.09 / 5.41, (b) 2.58 / 4.23 | |
| BLS verify random, metal | 2.46 / 3.16 | (a) 2.00 / 2.25, (b) 1.66 / 1.86 | |
| BLS contribute, metal | 0.826 / 1.025 | (a) 0.635 / 0.78, (b) 0.52 / 0.64 | |
| BLS beacon, metal | 0.634 / 0.756 | (a) 0.61 / 0.745, (b) 0.48 / 0.59 | |
| BLS setup, cpu | 3.855 / 10.356 | (a) 4.56 / 8.90, (b) 4.17 / 7.48 | js18 is under its floor: the note's js rows predate the merges |
| BLS contribute, beacon, cpu, s18 | 2.652, 2.187 | 2.42, 2.01 | |
| BN254 setup, metal, js18 | 1.870 | about 0.7 | composes 1,984 ms in the probe; a ladder on the pool 18.76 / 8.2 = 2.29 us, on the device 0.559, both 0.449: 0.196 of the pool alone (G2: 3.29, 1.994, 1.24: 0.377); with 15% of a compose not ladders (assumed) C 351, A 72, B1 70, B2 200 = 693 ms. An estimate, as BLS12-381's port reached 0.70 of its CPU with a device 1.7x its pool |
| BN254 zkey contribute, js18 | 1.107 | about 0.40 | secret kernel at 1.3 x 0.336 s of GPU beside the pool's 1.06: 0.31, + 0.09 |
| BN254 zkey beacon, metal, js18 | 0.430 | 0.33 | device 0.336 s beside the pool's 0.85: 0.24, + 0.09 |
| BN254 zkey beacon, cpu, js18 | 0.894 | 0.85 | 402,933 x 18.76 us / 9.4 = 0.80, + 0.05 |

A proof, ms, 2^18:

| path | measured | floor | arithmetic |
|---|---|---|---|
| BLS wgpu, native | 190.9 | 95.2 | Metal's proof on the same GPU and the same plans; 63 to 70 M mixed additions a second in WGSL against 177 M in MSL |
| BLS cpu | 248.5 | (b) 195 | 12-19 note: H 97.7, grouped witness MSMs 73.5, transforms 21.7 |
| BLS metal | 95.2 | (a) 82.6, (b) 54.5 | 12-19 note |
| BN254 cpu | 129.3 | about 102 | H: 9 windows x 524,288 inserts x 77 ns (BLS12-381's 180 at 10.9 / 25.4) + buckets and split 38 ms-thread = 402 / 9.4 = 42.7; witness MSMs grouped at the same ratio of BLS12-381's 73.5: 31.4; transforms 3 x 76.7 / 9.4 = 24.5; gather and pointwise 3.3 |
| BN254 cpu, keccak256 | 91.8 | about 75 | 42.7 + 5 + 24.5 + 2 |
| BN254 metal | 40.5 | about 34 | H's 5.2 M mixed additions at 361 M/s (BLS12-381's 177 by the two Fq rates, 4.14 and 2.03 G/s) 14.5 against 16.8; a crude cut, and the pool's B in G2 is beside it at 38 |

## Ranking by absolute headroom

Measured less floor at the larger size run here, with how often it is paid: a proof, a
circuit (a setup, a verify, or a contribution to one key), an ecosystem (a ceremony's
phase 1, or one contribution to it). Seconds are not one currency across the three; the
list is by seconds as asked.

| # | segment | path | paid | measured | floor | headroom | kind |
|---|---|---|---|---|---|---|---|
| 1 | prepare phase2 | BLS, metal | an ecosystem | 38.2 s p17, 199 p19 | 17 (a), 12 (b); 78, 55 at p19 | 21 to 26 s p17, 121 to 144 s p19 | schedule, then kernel |
| 2 | prepare phase2 | BLS, cpu | an ecosystem | 42.9 s p17 | 36.1 | 6.8 s (1.5 at a pool of 8.2) | pool |
| 3 | prepare phase2 | BN254, metal | an ecosystem | 8.9 to 10.3 s p17, 43.7 p19 | 6.7, 30 | 2.2 to 3.6 s, 14 s | idle pool, killed buffers |
| 4 | contribute | BN254, phase 1 | a contribution | 2.31 s p17, 10.0 p19 | 0.8, 3.5 | 1.5 s, 6.5 s | no secret device kernel |
| 5 | setup, verify exact | BN254, metal | a circuit | 1.87 s js18, 7.18 prod_large_O2 | 0.7, about 2.7 | 1.2 s, about 4 s | ladders never reach the device |
| 6 | zkey contribute | BN254 | a circuit, a contributor | 1.11 s js18, 4.87 prod_large_O1 | 0.40, about 1.7 | 0.7 s, 3.2 s | as 4 |
| 7 | prepare phase2 | BN254, cpu | an ecosystem | 25.6 s p17 | 23.3 | 2.3 s (none at 8.2) | pool |
| 8 | setup, verify exact | BLS, cpu, s18 | a circuit | 10.36, 10.67 s | 8.90 (a), 7.48 (b) | 1.5 to 2.9 s | pool, tables |
| 9 | setup, verify exact | BLS, metal, s18 | a circuit | 5.94, 6.31 s | 5.15, 4.00 | 0.8 to 1.9 s | device G2 kernels |
| 10 | verify random | BLS, metal, s18 | a circuit | 3.16 s | 2.25, 1.86 | 0.9 to 1.3 s | reduce MSMs on the CPU by policy |
| 11 | verify, prepared | BLS | an ecosystem, a verifier | 2.68 s p17, 8.76 p19 | 2.0 | 0.7 s, about 2 s | MSM plans a block |
| 12 | contribute, beacon | BLS, metal, phase 1 | a contribution | 1.69, 1.70 s p17 | 1.35, 1.40 | 0.3 s each, 2 s at p19 | device at 8,192 threads |
| 13 | beacon | BN254, metal, phase 1 | an ecosystem | 1.02 s p17, 4.06 p19 | 0.66 | 0.4 s, 1.4 s | idle pool, 221 to 363 ms buffers |
| 14 | zkey contribute, beacon | BLS, metal | a circuit | 0.83, 0.63 s js18 | 0.52 to 0.64 | 0.2 to 0.3 s | |
| 15 | prove | BLS, wgpu native | a proof | 190.9 ms | 95.2 | 96 ms | WGSL Fq multiply, tails |
| 16 | prove | BLS, cpu | a proof | 248.5 ms | 195 | 53 ms | H 38 to 44, witness 25, transforms 12 |
| 17 | prove | BLS, metal | a proof | 95.2 ms | 82.6, 54.5 | 13 to 41 ms | witness accumulate 12, H accumulate 9.6, reduces and merges 7, B in G2 beside |
| 18 | prove | BN254, cpu | a proof | 129.3 ms | 102 | 27 ms (13 at 8.2) | pool; transforms 3 to 5 |
| 19 | cold prove in process | both, metal | a one-shot proof | prepare 28.8, 41.3 ms; first proof + 33, + 45 | the CPU's 17.0, 27.5 | 12 to 14 ms, not traced | key upload, pipelines |
| 20 | prove | BN254, metal | a proof | 40.5 ms | 34 | about 6 ms | both sides bound it |

## Lane candidates

1. **BLS12-381 Metal `prepare phase2`.** Measured 38.2 s at power 17 (35.97 s of it device
   transforms in series), 199 s at power 19. Floor 17 s (a), 12 s (b), arithmetic above.
   Hypothesis, in two parts. Schedule: `prepare_phase2_inner` runs the four sections one
   after another (`ceremony/src/prepare.rs:980-999`) and `cpu_blocks`
   (`ceremony/src/bls.rs:1219`, called at `:969`) splits each section by
   `cpu_rate_g1` 350 and `cpu_rate_g2` 600 (`metal/src/bls12_381/ceremony.rs:1226-1231`),
   figures from before the radix-4 CPU ladder: today the pool is 0.59 of the device on G1
   and 2.26 times it on G2. Give the pool section 3 while the device runs sections 2, 4
   and 5. Kernel: `lagrange` (`ceremony.rs:531`) dispatches 8,192 G1 or 4,096 G2
   butterflies a buffer (`:574-611`), the width `9eb8cc9e` left for products by cutting
   them in time; the same cut takes G1 from 2.29 to about 1.36 us and G2 from 12.5 to
   about 4. A shader change, so the CUDA and wgpu port-text tests gate too.
2. **Native wgpu BLS12-381 proof.** 190.9 ms against Metal's 95.2 on one GPU. Floor: Metal's
   proof. Hypothesis: the rolled Fq multiply in `gpu-layout/src/bls12_381/emit` (point
   additions at 63 to 70 M/s against 177 M) and the tails' chains, as `c6346d66` left them.
   The browser, where the same text runs, was not measured here.
3. **BN254 Metal compose on the device.** 1.87 s a setup on js18 and 7.18 on
   `prod_large_O2`, the same again for an exact verify. Floor about 0.7 and 2.7 s, an
   estimate. Hypothesis: `setup::compose` (`ceremony/src/setup.rs:1946`) hands an engine
   only its multiexp slots (`ceremony/src/curve.rs:462`), which after the merges are under
   Metal's 256; the ladders run on the pool (`glv::mul_sums_xyzz_in`, `setup.rs:2082`).
   Port BLS12-381's `mul_sums` with its two-ended split
   (`metal/src/bls12_381/ceremony.rs:698-843`) onto BN254's `cer_point_mul` kernels
   (`metal/src/ceremony.rs:793`), where the device is 4.1 times the pool on G1.
4. **A constant-time key scale for BN254 on Metal.** `zkey contribute` 4.87 s at 2^20 and
   1.11 at 2^18, `powersoftau contribute` 2.31 s at power 17 and 10.0 at power 19, on
   either backend. Floor about 1.7, 0.40, 0.8 and 3.5 s, estimates from BLS12-381's ratio.
   Hypothesis: `apply_secret_key_g1` and `_g2` ignore the engine (`curve.rs:381-398`);
   BLS12-381's secret kernel is `metal/src/bls12_381/ceremony/secret.rs`. Needs the
   security review a secret on a device needs, and its `ct-audit` rows.
5. **BN254 Metal phase 1: the pool beside the device, and buffers cut in time.** Prepare
   8.9 s at power 17 with no kill, 10.3 to 10.9 with one or two, 43.7 at power 19; beacon
   1.02 and 4.06 s. Floor 6.7, 30, 0.66. Hypothesis: `FftGroup::BUDGET` is 2^18 G1 and
   2^16 G2 ladders a buffer (`metal/src/fft.rs:229`, `:278`), 146 and 131 ms, where the
   BLS12-381 engine found 120 ms buffers killed (`bls12_381/ceremony.rs:68-74`); at least
   7 kills in 5 runs here. `apply_key` puts a 2^18 chunk in one buffer (`ceremony.rs:410`,
   `:897-945`), 221 to 363 ms. And `process_section` (`ceremony/src/prepare.rs:1084`) keeps
   the pool on blocks under 2^12 only: 5.0 s of CPU in a 9.46 s prepare.
6. **BLS12-381 Metal proof, the accumulations.** 95.2 ms against 82.6 and 54.5. Witness
   accumulate 21.7 ms against 9.7 with affine pre-sums normalised on the pool while H runs,
   H accumulate 37.3 against 28.0 at whole-GPU width, the reduces and merges 18.0 against
   11.3 (`metal/src/bls12_381/msm.rs:57-85`, `:497`). This holds the queued BLS8 (top-window
   merge and H reduce, 5 to 6 ms of the 41).

Next after the six: the CPU transforms on both curves (the queued BLS7), 33.5 to 36.5 ms
against 21.7 on BLS12-381 and 27.2 to 29.8 against 24.5 on BN254. Three pipelines are 230
ms-thread on BN254 and run in 28.7 to 29.8 ms, a pool worth 7.7, and one alone is worth 7.2
(`ntt/src/lib.rs:317-340`). On keccak256 and rsa2048 the transforms are 29% of a CPU proof.

## The known leads, placed

- G2 FFT passes in `prepare phase2` not cut in time: confirmed, 12.5 us a butterfly, but it
  is the smaller half of candidate 1. The larger is that the device is given G2 at all and
  that sections are serial; G1's pass is latency bound too (2.29 against 1.36).
- BN254 Metal `apply_key` buffers of 125 to 221 ms: confirmed and longer in phase 1 (221 to
  363 ms). No kill in 29 BN254 beacons on Metal; the FFT's shorter buffers were killed 7 times.
  Candidate 5.
- BLS12-381 CPU transforms 33 against 21.7: confirmed (33.5 in the proof, 35.4 to 36.5
  alone). BN254 has the same shape at 4 ms. After the six.
- BLS12-381 Metal top-window merge and H reduce: 10.5 ms against 6.6, unchanged. In
  candidate 6.
- BN254 shifted tables built for all four queries: not measured. The tables are opt-in
  (`with_shifted_bases`) and cost prepare time and memory, no proof's ms. Last.
- Contribute on BN254 is CPU-only: confirmed and sized, rows 4 and 6. Candidate 4.

## Surprises, and null findings

- BLS12-381's Metal prepare beats its CPU by 1.12x at power 17 and 1.22x at power 19, and
  its device is 2.26x slower than the pool on the G2 blocks it takes.
- An environment-only test of the split did not settle it. Two rounds at power 17, load 5
  to 17, each output `cmp`-equal: default 40.1 and 39.7 s; `G16_BLS_METAL_FFT_CPU_RATE_G2=
  100000` (all of G2 on the pool) 32.3 and 39.3; with `_G1=590` as well 37.5 and 35.5;
  `_G2=1700` 37.3 and 35.4. With the sections serial, moving G2 to the pool only changes
  which side idles, so the knobs alone are worth 0 to 8 s and the schedule is the work.
- BN254's `--backend metal` is slower than the CPU for setup (1 to 4%) and for both
  contributions (2 to 6%) on every input; only `beacon`, `prepare` and the random check's
  combine use the device.
- BLS12-381's phase 2 on Metal reached the 12-19 note's floor (a) in two days; that note's
  js rows are stale (the CPU's js18 setup is 0.92 of its floor (b)).
- `powersoftau verify` on a prepared file is 2.8 to 3.1x BN254's on BLS12-381 at power 17,
  0.49 s of it subgroup checks BN254's G1 does not need.
- The cuts the 12-18 note charged a Metal proof 15.5 ms for are gone: profile and shipped
  are 95.1 and 95.4.
- BN254's Metal proof is bound by the GPU and by the pool's B in G2 within 3 ms of each
  other; taking time off one side alone buys at most that.
- Null: nothing new on the BN254 CPU ladders, composes or key scales. Each is within 1.05
  to 1.20x of its one-thread kernel over 9.4 P cores and level at the pool of 8.2 these
  runs had. Null: BLS12-381's CPU phase 1 the same (1.19x, 1.03x at 8.2).

## Not measured

- A quiet machine. Every whole-pool CPU figure is an upper bound; the power-19 CPU cells
  ran at load 19 to 47.
- The browser, Safari and phones (out of scope here), and wgpu on BN254.
- Cold proofs in a fresh process; what `prepare` and the first proof's extra 33 to 45 ms
  on Metal are made of.
- A one-thread constant-time ladder on BN254, and the merged ladder counts of BN254's
  composes (`ceremony_trace` counts slots as they were before `005e78b9`), so candidates 3
  and 4 rest on ratios, not on op counts.
- Power 20 and up, and `prepare` on a prepared-size BN254 file with the pool beside.
- The production builds on BLS12-381, and prod_small on either curve.
- snarkjs on the ceremony outputs; the checks are snarkrs' own verifiers and `cmp`.

## Commands

`B` is `target/release/snarkrs`, `E` `target/release/examples`, `A` `bench/artifacts`,
`AB` `bench/artifacts-bls12381`, `PT` the curve's ptau, `R` a circuit's r1cs, `D` a scratch
directory, `H` a 32-byte beacon hash.

```sh
cargo build --release -p snarkrs --features metal
cargo build --release -p snarkrs-ceremony -p snarkrs-groth16 -p snarkrs-msm -p snarkrs-metal -p snarkrs-ntt --examples
cargo build --release -p snarkrs-wgpu --example bls_wgpu_ab

# phase 0, proving: three rounds, b in cpu metal
$B bench --artifacts $A --variant $v --backend $b --mode both --reps 15 --csv $D/$v-$b-$r.csv --snarkjs $(which snarkjs)
CPU=0 BN=0 $E/bls_wgpu_ab js_16x16_d32

# phase 0, phase 2: a round, b in cpu metal
$B -v groth16 setup $R $PT $D/c0_$b.zkey --backend $b          # cmp c0_metal.zkey c0_cpu.zkey
$B -v zkey contribute $D/c0_cpu.zkey $D/c1_$b.zkey --name=z1 -e=survey --backend $b
$B -v zkey beacon $D/c1_$b.zkey $D/cb_$b.zkey $H 10 --name=zb --backend $b
$B -v zkey verify r1cs $R $PT $D/cb_$b.zkey --backend $b
$B -v zkey verify r1cs $R $PT $D/cb_$b.zkey --check=random --backend $b

# phase 0, phase 1: a round, c in bn128 bls12381, p in 15 17 19
$B powersoftau new $c $p $D/p0.ptau
$B -v powersoftau contribute $D/p0.ptau $D/p1_$b.ptau --name=c1 -e=survey --backend $b
$B -v powersoftau beacon $D/p1_$b.ptau $D/pb_$b.ptau $H 10 --name=b --backend $b
$B -v powersoftau prepare phase2 $D/pb_cpu.ptau $D/pf_$b.ptau --backend $b   # cmp pf_metal pf_cpu
$B -v powersoftau verify $D/pb_metal.ptau; $B -v powersoftau verify $D/pf_cpu.ptau

# counts
$E/ceremony_trace --prepare 15 --prepare 17 --contribute 17 $A/js_16x16_d32/circuit.r1cs
$E/bls_ceremony_trace counts 17
PROBE_FIXTURE=$PWD/$A/js_16x16_d32 $E/cpu_trace

# segments, CPU
$E/setup_stages $A/js_16x16_d32/circuit.r1cs bench/ptau/ppot_0080_18.ptau
$E/bls_ceremony_trace segments 17 $D 3      # D: pot_b.ptau, pot_final.ptau
$E/bls_ceremony_trace phase2 18 $D $AB/js_16x16_d32/circuit.r1cs 3   # D: pot_final.ptau, c0.zkey, cb.zkey
ROUNDS=7 $E/bls_cpu_trace $AB/js_16x16_d32 segments; $E/bls_cpu_trace ntt 18
ROUNDS=5 $E/msm_shape $A js_16x16_d32 js_8x8_d32 keccak256 rsa2048
$E/pipeline_cost 18; PROBE_REPS=3 $E/cpu_intrinsics; $E/glv_cost 256 1024; $E/bls_ladder 1024 5

# segments, Metal
$E/bls_cer_phase2 segments $AB/js_16x16_d32/circuit.r1cs $PT $D/c0.zkey 3
ROUNDS=4 $E/bls_metal_trace $AB/js_16x16_d32 segments
G16_METAL_CB_TIMES=1 $B bench --artifacts $A --variant js_16x16_d32 --backend metal --mode warm --reps 3
G16_METAL_CB_TIMES=1 $B powersoftau prepare phase2 $D/pb_cpu.ptau $D/x.ptau --backend metal
G16_METAL_CB_TIMES=1 G16_BLS_METAL_PROFILE=1 $B powersoftau prepare phase2 $D/pb_cpu.ptau $D/x.ptau --backend metal
G16_BLS_METAL_FFT_CPU_RATE_G2=100000 $B powersoftau prepare phase2 $D/pb_cpu.ptau $D/x.ptau --backend metal
```

A command's buffers are its `[cb]` lines, summed by label. Load before a block: `sysctl -n
vm.loadavg`.
