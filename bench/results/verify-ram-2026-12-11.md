# Verify past RAM: the H check, the random check, the Lagrange check and macOS malloc, 2026-12-11

Question: the four things `setup-ram-2026-12-09.md` left open. What `zkey verify`'s H check
and `ptau verify`'s Lagrange check cost with their scalars out of core, where `--check random`
holds its 2 GB, why the default macOS malloc sits 0.6 to 1.6 GB over the limit, and whether
the per-signal counts matter.

## Method

| | |
|---|---|
| machine | Apple M2 Max, 12 cores, 96 GiB, macOS 27.2.1, shared with three other lanes |
| main | `f6e4d950`, `cargo build --release -p snarkrs` |
| branch | `verify-mem`, same build |
| measure | `/usr/bin/time -l` (CPU seconds, peak memory footprint), `footprint -p` once a second for the timelines, `vmmap` for what the allocator holds |
| inputs | the 18.7M-constraint circuit and `ppot_0080_25.ptau` of `setup-ram-2026-12-09.md`, its `p25_0.zkey` and contributed `p25_1.zkey`; `onion_p22` on `ppot_0080_22`; prepared ptaus of BN254 2^20 and BLS12-381 2^18 |

The load average was 20 to 80 for the whole day (other lanes' proving, zig and clang
builds), so wall times here are worthless and appear only beside the CPU seconds they belong
to: RAM is the result, and time is CPU seconds (user + sys) of interleaved runs. "Live" is
the peak footprint with `MallocLargeCache=0`, "default" with the malloc as it ships.

## What changed

Always on, the bytes and the verdicts as before:

- `--check random` computed two scalars per constraint row for the whole domain before its
  first multiexp (`lagrange_scalars`, 64 B a row, 2.1 GB at 2^25). They are now made
  2^21 rows at a time, beside the bases of the same rows (`LagrangeScalars::rows`), 128 MB
  whatever the circuit. No gate: it is the same work in the same tasks, and it measured no
  slower (below).
- `compose` keeps a task's seven work vectors from task to task on each worker instead of
  allocating them per task. `vmmap` of a spilled verify showed about a hundred freed blocks
  of 2.2 to 3.1 MB, no two sizes alike, 270 MB, in macOS malloc's cache, which is what
  those vectors are. What it bought in footprint is not settled (malloc section); it is
  kept because it measured no slower and is some 700 fewer allocations a chunk.

Gated by `G16_CEREMONY_MEM`, engaged only when the estimate is over the limit:

- **Out-of-core scalar NTT** (`spill::scalar_ntt`), the four-step split `spill::ifft`
  already does for groups, forward and over the field. `zkey verify`'s H check and `ptau
  verify`'s Lagrange check are the same shape, `<points, r>` against `<other points,
  NTT(r)>`, and both held `r` and the twiddles for the whole block, 48 B a point. Under a
  limit that does not fit that, the scalars go to a scratch file as they are drawn (16 B
  each for the H check's 128-bit coefficients, 4 B for the Lagrange check's 32-bit ones),
  the first sum is taken chunk by chunk on the way, and the transform's output is never
  assembled: sweep 2 hands it out a piece at a time with the positions it belongs to, runs
  of consecutive points at a stride, and the second sum gathers those points from the mapped
  section. Both sums are the same group elements, so the verdict is the in-RAM one.
  `spill::scalar_plan` gives a multiexp piece up to half the limit and the slab the rest.
- **Per-signal counts** (12 B a signal) are dropped once the bucket ranges are planned. A
  range load counts its own terms first, a second sequential read of its bucket, so the
  range budget no longer pays for them.
- **`spill::release_freed`** between the chunks and ranges of a spilled run; see the malloc
  section.

`zkey verify init`'s H check takes the same gate, from the environment.

## Power 25

Peak footprint, GB (a 2048 MiB limit is 2.15 GB, 1024 MiB is 1.07). Every setup output is
`cmp`-identical to `p25_0.zkey` (9 branch runs, 2 of main) and every verify printed `ZKey
Ok!` (18 branch runs, 9 of main). One run a cell, except where several builds of the
branch ran the same configuration, which are all listed. Cells marked 12-09 are main's
from `setup-ram-2026-12-09.md`, the same code.

| step | limit MiB | main live | main default | branch live | branch default |
|---|---:|---:|---:|---:|---:|
| setup | 2048 | 1.66 (12-09) | 2.36 | 1.60 | 1.82, 1.86, 1.85 |
| setup | 1024 | 0.75 (12-09) | 1.28 | 0.76 | 0.90 |
| zkey verify r1cs | 2048 | 1.83 (12-09) | 2.98 | 1.83 | 1.99 |
| zkey verify r1cs | 1024 | 1.83 | 2.20, 2.12, 2.66 | 0.77 | 1.02, 1.07, 0.94, 0.95, 0.93 |
| zkey verify r1cs, random | 2048 | | 4.62 | 1.83 | 2.01 |
| zkey verify r1cs, random | 1024 | 2.49 | 3.12 | 1.28 | 1.32 |
| zkey verify r1cs, random | auto (in RAM) | 3.31 | | 3.31 | |

- **The H check's floor is gone.** At 1024 MiB `zkey verify r1cs` held 1.83 GB live, the
  H check's scalars and twiddles, whatever the limit; it now holds 0.77, which is setup's
  own peak (B2's largest slot). The H check itself runs at 0.55 to 0.62 GB there: a 2^24
  slab (512 MB of the 848 the limit leaves beside a 2^19 piece) and the piece. At 2048 MiB
  the estimate (1.6 GB and a 2^19 chunk) fits, so the check stays in RAM and the peak is
  the same 1.83.
- **The default malloc is inside the limit** in every row but the random check at 1024,
  which the live set misses too. Main sat 0.4 to 1.2 GB over its live set, the branch 0.04
  to 0.3. See the malloc section for what did that.
- **The random check** at 2048 went from 4.62 GB to 2.01: the Lagrange scalars (2.1 GB),
  the lists now budgeted for the check's own scalars `r` (32 B a signal, 0.6 GB, held for
  the whole of setup, which the gate did not count), `r` dropped before the H check, and
  the malloc. At 1024 it holds 1.28 GB live: `r` and the combination's chunks are over the
  limit alone, so the lists get the least a range may be. In RAM its peak does not move
  (3.31 GB, the IC and C list beside `r`): the scalars were never the peak there.
- **Per-signal counts.** 12 B a signal, 0.22 GB here: 13% of the gated peak at 2048 MiB and
  30% at 1024. They were held to the end of the run and subtracted from the range budget.
  Now they live for the counting walk only (the timeline shows 230 MB for its duration,
  then 20 to 90 MB through the bucket walk), and a range gets their share: at 2048 MiB a
  range may take 1398 MiB where it took 1185. The live peak at a given limit is therefore
  the same, by construction, with fewer and larger ranges.

CPU seconds (user + sys), single runs at load 20 to 60, so a few percent either way is
noise:

| step | limit MiB | main | branch |
|---|---:|---:|---:|
| setup, default | 2048 | 1094 | 1089, 1107, 1057 |
| setup, default | 1024 | 1083 | 1033 |
| zkey verify r1cs, default | 2048 | 1270 | 1277, 1294 |
| zkey verify r1cs, default | 1024 | 1216, 1311, 1281 | 1348, 1310, 1297, 1291, 1300 |
| zkey verify r1cs, live | 1024 | 1313 | 1367 |
| random, default | 2048 | 915 | 899 |
| random, default | 1024 | 926 | 992, 1052, 1005 |
| random, live | 1024 | 963 | 978, 1101 |
| random, live | auto | 977 | 968 |

Setup is level. So is `zkey verify r1cs` at 1024 MiB, where the H check goes out of core:
the last two runs of each side are two interleaved pairs, the order swapped between them,
and the branch took 0.985 and 1.015 of main's CPU seconds, its H check lap 33.7 s against
36.3 and 22.6 against 20.5 (walls 307 against 299 s and 194 against 150, the load falling
from 32 to 18 through the second pair). The earlier singles, 7 to 11% apart, were the load.
The random check at 1024 costs up to 14% more, because nothing is left for the lists there
and C composes from ranges of 8192 signals; at 2048 it costs nothing.

## In RAM, 2^22

`onion_p22` on `ppot_0080_22`, `G16_CEREMONY_MEM` unset, `MallocLargeCache=0`, main against
the branch, six rounds, the order of each pair alternating by round, load 37 to 77. Every
setup output identical to main's.

| step | main CPU s, median (range) | branch CPU s, median (range) | ratio | wall ratio of medians | main live MB | branch live MB |
|---|---:|---:|---:|---:|---:|---:|
| setup | 56.65 (56.0 to 57.1) | 56.3 (55.9 to 56.5) | 0.994 | 0.94 | 269 to 286 | 270 to 288 |
| zkey verify r1cs | 81.1 (80.3 to 82.5) | 81.0 (80.2 to 82.4) | 0.999 | 0.83 | 680 to 701 | 677 to 681 |
| zkey verify r1cs, random | 103.9 (103.3 to 104.3) | 102.9 (102.4 to 104.7) | 0.990 | 1.15 | 798 to 872 | 666 to 794 |

CPU time is level to 1% on all three, inside each side's own spread. The wall ratios (0.94,
0.83, 1.15) are what this machine's load does to six runs of 10 to 30 s and say nothing:
the walls of one configuration span a factor of two (random on main 13.9 to 32.2 s, on the
branch 17.2 to 29.3). An earlier four-round set with main always first gave CPU ratios of
0.995, 1.000 and 1.004. The random check's live peak is lower by the Lagrange scalars it no
longer holds whole.

## `ptau verify` of a prepared file

`powersoftau verify` of the prepared BN254 2^20 and BLS12-381 2^18 files of
`ceremony-ram-2026-12-09.md`, two interleaved rounds, every run `Powers Of tau file OK!`.
Peak footprint in MB, CPU in seconds:

| file | config | live MB | default MB | CPU s |
|---|---|---:|---:|---:|
| BN254 2^20 | main | 349, 351 | 671, 693 | 57.6 to 58.8 |
| BN254 2^20 | branch, auto (in RAM) | 348, 347 | 687, 683 | 58.1 to 61.2 |
| BN254 2^20 | branch, 64 MiB | 67, 67 | 114, 116 | 74.1 to 83.3 |
| BN254 2^20 | branch, 16 MiB | 30, 30 | 76, 77 | 93.3 to 107.9 |
| BLS12-381 2^18 | main | 194, 193 | 410, 401 | 41.7 to 43.7 |
| BLS12-381 2^18 | branch, auto (in RAM) | 194, 194 | 402, 413 | 41.8 to 42.4 |
| BLS12-381 2^18 | branch, 64 MiB | 120, 121 | 226, 223 | 46.5 to 47.3 |
| BLS12-381 2^18 | branch, 16 MiB | 41, 41 | 93, 88 | 54.0 to 59.0 |

In RAM nothing moved. Under a limit the Lagrange check stops being the peak: 67 MB at 64
MiB on BN254 is what the rest of the verify holds (the unprepared verify of the same power
is 69 MB), against 349. It costs CPU: 28 to 43% at 64 MiB and 60 to 86% at 16 MiB on BN254,
11% and 27 to 39% on BLS12-381, most of it the multiexps, which a limit that small cuts to
2^16 and 2^14 points where the in-RAM check takes 2^20. No power-28 file was at hand: the
block whose scalars are 16 GB there (2^29 points, 48 B each) would go through a 2^16-slab
split at the least, and nothing here measures it.

## macOS malloc

What held the 0.6 to 1.6 GB. `vmmap` of a spilled power-25 setup at its high points shows
it all as `Malloc Large (empty)`, 90 to 160 regions, 175 to 490 MB dirty, plus 44 to 127 MB
of `Malloc Small (empty)`: freed blocks the allocator keeps mapped and dirty. A probe (a
few lines of Rust that allocate, touch and free, with `footprint -p` after each step) on
this machine, macOS 27.2.1:

| step | footprint |
|---|---:|
| 100 blocks of 2 to 3 MB freed | 175 MB |
| 3 blocks of 74 MB freed after that | 390 MB, all of them kept |
| `malloc_zone_pressure_relief(NULL, 0)`, or on the default zone | returns 0, the same |
| 12 s later | the same |
| the same frees under `MallocLargeCache=0` | 1.2 MB |
| another run: 200 blocks of 3 MB, 40 of 30, 10 of 200 and 4 of 1000 MB freed | 7.3 GB, nothing live |
| another: 100 of 2 MB, 40 of 30 and 3 of 500 freed | 2789 MB |
| ... then 256 blocks of 4 MB allocated, never written, and freed | 4.4 MB |
| ... or 128 of 16 MB, or 64 of 64 MB | 3.5 MB, 3.3 MB |
| ... or 64 of 16 MB | 1217 MB |
| ... or 256 of 2 MB, 512 of 1 MB, 16 of 16 MB, 8 of 1 GB | nothing freed |
| ... or 256 of 16 MB one at a time, each freed before the next | nothing freed |

So a freed block over 2 MB goes to a cache that is bounded by entries, about 128, and not by
bytes: a gigabyte list of a range already composed stays in the footprint exactly as a 3 MB
task vector does. A later request reuses an entry only if the entry is large enough (a 700
MB request after the 500 MB blocks grew the footprint by 700 MB), so a spilled run's
footprint is its live set plus the last hundred-odd things it freed: the counting walk's
three vectors (223 MB), IC's range and multiexp pieces, each section's chunk vectors, the
range before this one. That is where the range loads peak: in a build whose release did
nothing, 760 MB sat cached when C's first range came in, and the footprint was 2.18 GB a
second later, against 50 MB and 1.45 GB in the live run. The size of the excess depends on
the machine only through that entry count, as far as the probe shows; a 16 GB Mac was not
tried.

What is ours, and what was done:

- `spill::release_freed`: on Apple targets, allocate 256 blocks of 4 MB, never touch them,
  free them. They push every older entry out, the allocator unmaps those, and the cache is
  left holding address space. 30 ms when it has 2.7 GB to unmap. Called after each chunk of
  a point section, before each range load, after the counts are dropped, at the end of a
  spilled setup, per piece of an out-of-core transform, and in the H check when a limit
  asked for the small chunk. Nothing in RAM calls it. It leans on what this macOS does, not
  on a contract: where the cache works otherwise it is 256 untouched allocations.
- `compose`'s per-task vectors, above. Alone, in two runs of a 2048 MiB setup: the plateaus
  0.18 GB lower in one (C at 1.54 GB against main's 1.75) and where main's were in the other
  (1.74), the peak 2.41 GB in both. The default malloc's footprint moves that much from run
  to run, so one run each does not settle it.

A spilled setup at 2048 MiB with the default malloc now follows the live timeline: 1.82 to
1.86 GB against 1.60 live, where main is 2.36 against 1.66. What is left over the live set
(0.04 to 0.3 GB) is, as far as the timelines show, what one chunk's tasks free between two
releases.

## Byte identity and rejection

- Setup at power 25, spilled at 2048 and 1024 MiB, default and live: 9 runs across the
  branch's builds, all `cmp`-identical to `p25_0.zkey`; the last is the final code but for
  the random check's verify. `zkey verify r1cs` of `p25_1.zkey`: `ZKey Ok!` in
  all 18, exact and random, the H check out of core (11 runs at 1024) and in RAM (2048,
  auto).
- `tests/setup_spill.rs`: a contributed `js_2x2_d16` key (2^14) verified in RAM and at a
  one-byte limit, exact and random, on BN254 and on BLS12-381 (new: its coefficients have
  their own bound and its scalar transform is another). Both accept, and both reject each
  of four changed keys with the same message, compared as strings: a byte of an A point
  ("A section ..."), two L points exchanged ("L section does not match"), two H points
  exchanged ("H section does not match"), an H point off the curve ("H section does not
  match: point 5 is off the curve ...", the same index through the transposed gather).
- `tests/prepare_spill.rs`: `powersoftau verify` of prepared BN254 (2^7, 2^10) and
  BLS12-381 (2^6, 2^9) files in RAM and at 0, 1 and 16 KiB: all accept, and each of the four
  Lagrange sections with two points of a block exchanged is rejected at the same block
  with the same message.
- Unit tests: `scalar_ntt` against the in-RAM transform on both curves at 2^1, 2^2, 2^7
  and 2^10, slabs from `sqrt(n)` (a column a slab, a row a piece) to the whole block, pieces
  of 1, 5, 64 and `4n`, with and without the H check's coset, 128-bit inputs in 16-byte
  records, and a scalar too wide for its record refused; `scalar_plan`'s arithmetic;
  `LagrangeScalars::rows` in pieces against the whole and against a direct sum on a
  hand-built circuit of 3 blocks and 100 rows; `verify_lagrange` in RAM and at a zero limit.
- On the final code, `G16_REQUIRE_TESTS=1` with `SNARKJS` and `G16_SNARKJS` naming snarkjs
  0.7.6: ceremony lib 49, `setup` 4 (the live `snarkjs groth16 setup` comparison among
  them), `setup_spill` 3, `prepare_spill` 5, `phase1` 23, `phase2` 13, `bls12_381` 7, all
  pass. Clippy with `-D warnings` on the crate's lib, tests and examples is clean on
  aarch64-apple-darwin and on x86_64-unknown-linux-gnu.
- No scratch file was left by a run that finished. Three were left by runs that did not:
  two that panicked (below) and one that was killed.

## Tried and rejected

- **`malloc_zone_pressure_relief`** after each chunk (first build) and also before each
  range load (third): it returns 0 and frees nothing. Power-25 setup at 2048 MiB, default
  malloc: 2.37 and 2.41 GB against main's 2.36. The earlier note's finding, now with the
  reason.
- **Per-task reuse alone**: 2.41 GB peak, as above; the peak is at the range loads.
  Kept for the allocations it saves, not for a footprint it was not shown to move.
- **A slab of the bare `sqrt(n)`** when the limit leaves nothing for it: `ptau verify` of
  BN254 2^20 at 64 MiB took 238 CPU seconds against 59, every column a 4-byte read and a
  32-byte write, and still held 279 MB because the multiexp piece stayed at 2^20 points.
  With a slab of at least 2^16 and the piece sized from the limit (`scalar_plan`) it takes
  74 to 83 s and holds 67 MB.
- **Lagrange scalars in pieces, first cut**: indexed the public signals' rows from a piece
  that ended before the constraints did, and `--check random` panicked on any circuit over
  2^21 rows. No test had more than one piece; the A/B at 2^22 caught it. Fixed, with the
  unit test above over pieces that end before, on and after the last constraint block.
- **Counting at grain resolution** (never holding 12 B a signal, even for the counting
  walk): not built. It needs the spill decision before the walk, from an upper bound, and a
  second walk when the bound was wrong. At power 25 the walk's 0.22 GB is under the later
  peak at any limit; it would matter past about 50M signals at a 1 GiB limit.

## What is not done

- The exact check's counting walk still holds 12 B a signal while it runs: 3.2 GB at 2^28
  signals. A `--check random` walk counts only the IC and C lists, 4 B a signal, since
  `a295da13`.
- `--check random` holds `r` for all of setup, and its chunks (2^19 rows of the combination
  under a limit, 2^20 points of the reduction always) beside it: 1.28 GB live at power 25
  whatever the limit, with `r` at 32 B a signal. `a295da13` holds it as `u128`, 16 B a
  signal (`zkey verify r1cs --check random` on the 2^21 circuit at 128 MiB: 475 to 416 MB
  peak); power 25 was not measured again. A counter-mode draw would hold nothing; not done.
- `release_freed` is tied to this macOS's allocator. Nothing tells a run that it stopped
  working except the footprint. The in-RAM path keeps the default malloc's excess (setup
  5.10 GB against 4.74 live in the 12-09 note); `MallocLargeCache=0` removes it there.
- BLS12-381's `compose` (`bls.rs`) allocates per task as BN254's did; not measured, not
  touched.
- The out-of-core H check was measured at power 25 on BN254 only; BLS12-381 is covered by
  the tests at 2^14. `ptau verify` under a limit was measured at 2^20 and 2^18 only.
- Done since: `zkey verify init` has an entry point that takes a `Spill`,
  `verify_from_init_spill_of` (`58d331f6`). The CLI reaches it through
  `verify_from_init_with`, which passes `Spill::from_env`, so `G16_CEREMONY_MEM` and
  `G16_CEREMONY_SPILL_DIR` limit it as they limit the r1cs form; `snarkjs_cli`'s
  `zkvi_spills_under_g16_ceremony_mem` holds the binary to that at 1 MiB, with a key that
  passes and one with two H points swapped.
- Done since: the CLI's help names `G16_CEREMONY_MEM` and `G16_CEREMONY_SPILL_DIR` on
  `ptau verify` and both `zkey verify` forms (`1c014064`) and on `groth16 setup`
  (`330700a1`).
