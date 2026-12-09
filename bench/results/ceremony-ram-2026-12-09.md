# Ceremony memory: what each step holds, and prepare past RAM, 2026-12-09

Question: which ceremony steps grow past RAM with the power, and what does `ptau prepare
phase2` cost when it schedules a block through a scratch file instead of holding it.

## Method

| | |
|---|---|
| machine | Apple M2 Max, 12 cores, 96 GiB, shared with other sessions |
| main | `0c4026d5`, `cargo build --release` |
| branch | `ceremony-ram` at the spill commit |
| measure | `/usr/bin/time -l`: wall, max RSS, peak memory footprint |
| inputs | phase 1 chains made with the CLI (`new`, `contribute`, `beacon`, then `prepare`) at 2^16, 2^18, 2^20; `ppot_0080_22.ptau` for setup and the PPoT verify |

Max RSS counts the clean pages of the mapped ptau, which the kernel drops and reads back;
the footprint does not, so it is the number that decides swap. macOS malloc's large
cache also keeps freed blocks in the footprint, which hides the working set at these
sizes, so the "live" columns run with `MallocLargeCache=0`. The default rows are one run
each on a loaded machine (load 3 to 24); the A/B section below is the timing evidence.

## Baseline on main

Phase 1, footprint in MB (RSS in brackets):

| step | BN254 2^16 | 2^18 | 2^20 | BLS 2^16 | 2^18 |
|---|---:|---:|---:|---:|---:|
| contribute | 227 (257) | 249 (351) | 253 (643) | 181 (225) | 200 (351) |
| beacon | 216 (246) | 249 (351) | 256 (646) | 177 (220) | 207 (358) |
| verify, unprepared | 59 (90) | 65 (168) | 69 (460) | 83 (126) | 90 (241) |
| prepare phase2 | 167 (197) | 528 (644) | 892 (1397) | 272 (361) | 679 (869) |
| verify, prepared | 98 (177) | 278 (573) | 994 (2152) | 150 (266) | 608 (1047) |

Wall, seconds: prepare 15.5 / 67.6 / 256 on BN254, 34.1 / 139 on BLS; contribute and
beacon 1.2 / 4.6 / 16.4 and 2.9 / 10.2.

Contribute, beacon and the unprepared verify are flat: they stream in chunks already.
Prepare and the prepared verify grow with the top block, 2^(power+1) points.

Phase 2, BN254 on `ppot_0080_22`:

| step | circuit | wall s | footprint MB | live MB | RSS MB |
|---|---|---:|---:|---:|---:|
| setup | onion_p21 | 4.0 | 1088 | | 2433 |
| setup | onion_p22 | 7.7 | 1388 | 782 | 4073 |
| zkey contribute | onion_p22 | 20.8 | 208 | | 1555 |
| zkey verify r1cs | onion_p22 | 9.3 | 1907 | 846 | 5933 |

Setup's RSS is two thirds mapped ptau and r1cs pages; its live set is about 190 B per
domain point at 2^22 (about 6 GB at 2^25, which is where the 38.9 GB RSS of a power-25
setup goes: mostly file pages). zkey contribute is flat. Setup and zkey verify do grow
linearly and are not gated yet.

## Memory model and gate

What the in-RAM prepare now holds for a block of `N` points is the block in working
coordinates plus a 2^16-point affine chunk it writes through:

| group | bytes a point |
|---|---:|
| BN254 G1 (`Xyzz`) | 128 |
| BN254 G2 | 256 |
| BLS G1 (`Pt`, affine) | 104 |
| BLS G2 | 200 |

Measured against it, BN254 2^20 (top block G1 2^21, estimate 286 MB) has a live peak of
342 MB: the estimate plus about 55 MB of process. The gate compares the estimate per block
against `G16_CEREMONY_MEM`: `auto` is free memory (`MemAvailable`, or `hw.memsize` times
`kern.memorystatus_level`) less a tenth of physical memory, capped at three quarters of
physical; `off` never spills; a number is MiB. On this machine `auto` is 73.7 GB, so every
block up to power 28 on both curves stays in RAM and nothing spills. A 16 GB machine
with 12 GB free (limit 10.4 GB) would spill G1 blocks from 2^27 and G2 blocks from 2^26 on
both curves, so a power-26 or larger prepare.

## In-RAM reductions (no spill)

Live footprint, MB, main against the branch; every output `cmp`-identical to main's:

| step | main | branch |
|---|---:|---:|
| prepare BN254 2^16 | 61 | 60 |
| prepare BN254 2^18 | 223 | 144 |
| prepare BN254 2^20 | 558 | 342 |
| prepare BLS 2^16 | 129 | 122 |
| prepare BLS 2^18 | 332 | 281 |
| verify prepared BN254 2^18 | 131 | 95 |
| verify prepared BN254 2^20 | 500 | 348 |
| verify prepared BLS 2^18 | 246 | 194 |
| verify PPoT 2^22 (full chain) | 1968 | 714 |

BLS 2^18 stays near 280 MB because the CPU's blocks up to 2^20 run side by side
(`CONCURRENT_MAX`), which is a speed choice kept as it was; past power 20 the top block
dominates. Verify still holds a block's scalars (32 B a point) for the NTT.

## Spill A/B

`ptau prepare phase2` with the limit forced below the top block's estimate (277 MB for
BN254 2^20's G1 2^21 block, 68 MB for BLS 2^18's G1 2^19 block) at about a half, a quarter
and an eighth, against main and against `auto`. Three rounds, the order rotated each
round, `MallocLargeCache=0`, every output `cmp`-identical to the in-RAM file. Another
session's zig builds held the load at 16 to 39 for the whole run, so wall times carry that
noise (one BN254 L69 run took 1524 s); CPU seconds (user + sys, from the later rounds) are
the steadier cost.

| config | limit MiB | wall median s | runs | CPU s | live footprint MB |
|---|---:|---:|---|---:|---:|
| BN254 2^20 main | | 298 | 298, 344, 259 | 2677 | 558 |
| BN254 2^20 auto (in RAM) | | 308 | 308, 332, 286 | 2678 | 354 |
| BN254 2^20 spill | 138 | 328 | 423, 319, 328 | 2665 | 218 |
| BN254 2^20 spill | 69 | 323 | 1524, 323, 265 | 2706 | 133 |
| BN254 2^20 spill | 35 | 332 | 331, 332, 347 | 2707 | 97 |
| BLS 2^18 main | | 126 | 132, 126, 126 | 1318 | 324 |
| BLS 2^18 auto (in RAM) | | 125 | 157, 124, 125 | 1316 | 271 |
| BLS 2^18 spill | 34 | 133 | 163, 133, 133 | 1345 | 119 |
| BLS 2^18 spill | 17 | 138 | 170, 138, 138 | 1402 | 76 |
| BLS 2^18 spill | 8 | 163 | 181, 163, 148 | 1490 | 69 |

What spilling costs: on BN254 the CPU time is the in-RAM path's to 1% at every limit, and
the wall medians sit 5 to 10% above it, inside this run's noise. On BLS12-381 the cost
grows as the limit shrinks, 2%, 6% and 13% of CPU (6%, 10% and 30% of wall), because an
eighth-size slab cuts the top block into sub-transforms of 2^9 and 2^10 whose passes have
less to batch. The twiddle pass is `n` products on top of the transform's `n/2 log n`; it
is paid for by the sub-transforms running as one set of passes over the slab
(`ifft_each`), without which a 32 MiB limit at BN254 2^18 cost 30% (77.6 s against 59.5).
I/O is not the cost: the scratch file is the block twice each way, megabytes per second
against a transform that runs for minutes, so the sweeps do not overlap it.

`auto` on this machine picks the in-RAM path, with medians of 308 s against main's 298 on
BN254 2^20 and 125 against 126 on BLS 2^18, and the same CPU time (2678 against 2677 s,
1316 against 1318 s): no regression past the noise.

## What is not done

- `groth16 setup` (live set about 190 B a domain point) and `zkey verify` (about 200 B)
  grow linearly, to about 50 GB at 2^28 (past a 64 GB machine) and past a 16 GB machine
  near 2^26, and have no gate yet. Their RSS is mostly mapped file pages, which do not cause swap.
- `ptau verify` of a prepared file still holds a block's scalars, 32 B a point, for the
  NTT: 16 GB for BN254's 2^29 block. An out-of-core scalar NTT would remove it.
- A device's sub-transforms go through the same seam (`ifft_many`, `accel_lagrange`) and
  were checked on Metal at power 10; no device timing was taken, and a CUDA device gets
  columns sized for host RAM, not VRAM.
- The two-coset block (BN254 power 28) is checked against the in-RAM split at 2^8 only.
