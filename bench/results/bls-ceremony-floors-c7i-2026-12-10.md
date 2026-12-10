# BLS12-381 ceremony on a c7i.2xlarge: floors per segment and headroom, 2026-12-10

Phase 2 of the intrinsic workflow for the ceremony commands: a floor per segment from the
exact counts and segment times in `bls-ceremony-c7i-2026-12-10.md` (source `900a74dd`),
then the ranking by absolute headroom. Analysis only, nothing was run. Measured numbers
are that file's warm medians at powers 16 and 19, 8-thread pool.

Two floors where they differ:

- **(a)** the algorithm and schedule the code has today, on IFMA kernels at their roof.
- **(b)** the best algorithm I know for the job, on the same kernels. Stated per segment.

## Result

| | p16 | p19 |
|---|---|---|
| pipeline, measured, s | 79.5 | 685.8 |
| pipeline, floor (a) | 22.6 | 185 |
| pipeline, floor (b) | 16.8 | 148 |
| ratio (a) / (b) | 3.5 / 4.7 | 3.7 / 4.6 |
| prepare phase2, measured | 60.46 | 544.55 |
| prepare phase2, floor (a) / (b) | 17.5 / 12.2 | 146 / 112 |

Nothing large is near its floor. 92% of the headroom is one kernel, the batched affine
ladder on scalar Fq. The group FFT's algorithm is not the problem: `(n/2) log n` ladders
is what every tool does and I know nothing under it; the algorithmic part of (b) is a
quarter of the G2 ladders and most of the inversion rounds, 34 s of the 432 at p19.

Three things in the brief or the baseline are wrong or stale and change how to read this:

1. **`beacon` and `zkey beacon` do not multiply by secrets.** Their key is a pure function
   of the public beacon hash (`rng_from_beacon_params`, and `zkey verify` recomputes it).
   Only `contribute` and `zkey contribute` need a constant-time ladder.
2. **`contribute` is not constant time today.** `mul_sums_in` recodes the secret
   scalars as sparse wNAF, takes a table entry by index and runs as many addition rounds
   as the busiest sum has digits; the inversion is ark's variable-time one. The floor
   below for `contribute` is for a constant-time ladder, so closing its gap means a
   different recoding, not only a faster kernel.
3. **The baseline predates the IFMA MSM work.** `900a74dd` is an ancestor of
   `99c35428`, `f440c2eb`, `d452cec6`, `a15c1cdb` (IFMA kernels at the port roof, Fq norm
   chain, vector running sum) and of `e0c16588` (IFMA Fr transform). Every MSM and NTT
   segment below (verify, prepared verify, the zkey checks) is probably already faster
   on main than its "measured" column, so their headroom is an upper bound. The ladder
   segments are not affected: `batch.rs` has no IFMA path on main.

## Assumptions the floors rest on

1. IFMA Fq mul and sqr cost 1.7 ns a lane of wall with all 8 threads, add and sub 0.18:
   the low end of the measured 1.7 to 2.3 all-thread range, which is the 1-thread port
   roof (5.94 ns, 0.63 ns) over 4 cores at the all-core AVX-512 clock (2.8 against 3.1
   GHz). Hyperthreads add nothing (0.93x measured), so usable parallelism is 4.
2. A ladder batch can run at that rate. It is the right shape (1024 sums in lockstep,
   one operation across all of them a round), but an addition round touches a third of
   the sums, so each addition pays 1.5 ns to compact lanes and 1.5 ns to gather its
   table entry (G1; 3 and 3 on G2, whose rows are twice as wide). Both are estimates
   from the 12-09 row-gather numbers (1.0 to 1.6 ns at 4 MiB), not measurements.
3. The three chain multiplications an element pays for the shared inversion run at
   throughput, not latency: the prefix products go as lane chains interleaved with the
   independent slope products, as `invert_pairs` already does with two.
4. **An inversion round does not get faster.** It is one scalar Fq inversion, 9.72 us
   on one thread, 2.6 us of wall a round with every thread inverting (the scalar
   all-thread factor 3.89 plus merging lane totals). Floor (a) keeps today's round
   count, floor (b) cuts it. A faster inversion (a 381-bit binary GCD is published at
   roughly a third of this; not measured here) would lower both and is not assumed.
5. Constant-time ladder (contribute, zkey contribute): regular signed width-5 recoding
   (every digit odd and nonzero, 26 additions a 128-bit part, 16-entry table), the entry
   chosen by a masked scan of the whole table, the second part's entry by applying the
   endomorphism to a second scan. The scan is bandwidth bound: 2 KiB a G1 lookup from L2
   at the 12-09 figure of 70 GB/s a core is 7.3 ns of wall, the repeat from L1 1.6. A
   constant-time inversion is taken as 1.2x ark's (a Fermat chain of 381 squarings).
6. MSM costs carry over from `bls-floors-c7i-2026-12-10.md` rescaled to 1.7 ns: a G1
   insert 15.7 ns (5M + 1S, 8 adds, layout 1.5, inversion share 2.5), G2 36.4 (15 Fq mul
   with the norm chain), a bucket reduction 43 and 141, tables past 2 MiB pay 2.5 or 5
   ns an insert. Plan: the window that minimises `windows x (entries x insert + 2^(c-1)
   x reduction)` for the scalar's real bit length, one range a window.
7. Serial BLAKE2b is 1.10 GB/s (the blake2 crate, measured). One stream cannot be
   split, so each hash is a latency chain; at the floor it runs beside the compute and
   costs wall only where it is the longest chain.
8. Page-cache write is 494 MB/s (measured on a 12.6 MB file; larger files measured 181
   to 357 with dirty throttling). The I/O floors assume a large file reaches the small
   file's rate when the dirty threshold is not crossed. This is the weakest intrinsic
   here: one `std::fs::write`, one size unthrottled.
9. Everything is in the page cache and nothing is near the RAM limit, as in the baseline.
10. Formats are fixed: every Lagrange block `2^0..2^top` is written, bytes equal snarkjs'.

## Per-op floor costs, wall ns over the pool

| op | arithmetic | floor |
|---|---|---|
| G1 affine dbl | 2M + 2S + 3M share = 7 x 1.7, 7 add 1.3 | 13.2 |
| G1 affine add | 2M + 1S + 3M = 6 x 1.7, 6 sub 1.1, compaction 1.5, gather 1.5 | 14.3 (table build 11.3) |
| G1 `+-` pair | 4M + 2S + 3M = 9 x 1.7, 10 add | 17.1 |
| G2 affine dbl | 10 + 7 = 17 Fq mul 28.9, 30 Fq add 5.4 | 34.3 |
| G2 affine add | 8 + 7 = 15 Fq mul 25.5, 25 Fq add 4.5, compaction 3, gather 3 | 36.0 (table build 30.0) |
| G2 `+-` pair | 23 Fq mul, 40 Fq add | 46.3 |
| endo | G1 1 mul; G2 `psi` 4 Fq mul + 4 add | 1.7; 7.5 |
| inversion round | 9.72 us / 3.89 + lane merge | 2,600 |

A ladder, us of wall (measured: G1 11.3 to 11.6, G2 20.6 to 20.9):

| ladder | field ops | inversion rounds | floor | measured / floor |
|---|---|---|---|---|
| G1, random scalar, today's wNAF schedule (a) | 126 dbl + 42.4 add + table = 2.37 | 0.38 a ladder = 1.00 | 3.37 | 3.4 |
| G1, public scalar (b) | 2.37 + 0.06 L3 gather | 2 rounds a step, 4096 a batch: 0.17 | 2.6 | 4.4 |
| G1, constant time | 128 dbl + 52 add at 18.2 (scan) + 16-entry table = 2.82 | 170 a batch x 1.2 = 0.52 | 3.33 | 3.4 |
| G2, random scalar (a) | 62.9 dbl + 43.3 add + table + 24 `psi` = 4.14 | 0.29 a ladder = 0.76 | 4.90 | 4.2 |
| G2, public scalar (b) | 4.14 | 134 a batch: 0.34 | 4.5 | 4.6 |
| G2, constant time | 64 dbl + 52 add at 50 (scan, `psi` on the fly) + table = 5.28 | 93 a batch of 512 x 1.2 = 0.57 | 5.85 | 3.6 |

Constant time costs nothing on G1 and 20% on G2 at the floor: more additions and a
table scan, but a third of the inversion rounds. The inversion is the part that does
not vectorise: 1.0 of the 3.37 us on G1, against 0.96 of today's 11.3.

## The group FFT's algorithm (prepare)

What the code does, from `bls.rs`: decimation in time over affine points; G1 in radix 4
(`mix_pass4`: three ladder sums a butterfly, `A = [v^2] x1`, `B = [v] x2 + [v^3] x3`,
`C = [v i] x2 - [v^3 i] x3`, five terms, B and C sharing doublings inside each sum), G2
in radix 2 (`mix_pass`: one four-part ladder a butterfly), twiddles equal to one skipped
on G2, `1/n` riding on the last pass as one more ladder a butterfly, then the `+-` pairs
on one shared denominator.

What others do. snarkjs (`ffjavascript` 0.2.60, `engine_fft.js`, read here):
`lagrangeEvaluations` is `G.ifft`, wasm `fftMix` and `fftJoin` passes, one `timesFr` a
butterfly. arkworks (`ark-poly` 0.5 `radix2/fft.rs`, read here): `*hi *= *root` on a
`DomainCoeff`, one 255-bit double-and-add a butterfly. gnark (0.14.0
`mpcsetup/lagrange.go`, read here): `kerDIF8G1` with one `ScalarMultiplication` a
butterfly on affine points. bellman's phase 2 and the perpetual powers of tau tooling
built on it do the same through `EvaluationDomain` with `group_mul_assign` (from memory,
not read here). Everyone runs `(n/2) log n` full-width variable-base products. This repo
already does fewer group operations than any of them (GLV, shared doublings, batched
affine).

The candidates, each checked against the counts:

- **Lagrange bases as MSMs of the tau powers.** `L_j = (1/n) sum_i w^(-ij) [tau^i]`: `n`
  MSMs of `n` terms. One of them at 2^19 is about 18 inserts a base, so `18 n^2` against
  the FFT's `1,600 n` group operations: 5,900x more. Dead at every size prepare runs.
- **Higher radix as multi-scalar sums.** Radix `2^k` needs `2^k - 1` doubling chains and
  `(4^k - 1) / 3` terms a butterfly. At the per-op floors (dbl 13.2, add 14.3, a table
  106): radix 4 as coded 25.7 us per 8 points per 3 passes, radix 4 with one table a
  point 25.0, radix 8 with shared tables 25.1, radix 16 29.3. The curve is flat: 2.5%.
  The only concrete item is that B and C build the tables of `x2` and `x3` twice (the
  trace's `tdbl` equals the term count), 2.6% of the G1 field work.
- **Windowed fixed-base tables for the twiddle powers.** They do not apply: a butterfly
  multiplies a variable point by a known scalar. A known scalar buys a better addition
  chain (wNAF, already used) and nothing on the doublings, which are 70% of a G1
  ladder's field work.
- **Pippenger buckets inside a butterfly.** A sum has 1 or 2 terms; buckets lose to
  wNAF below a few hundred terms.
- **Reusing block `n` for block `2n`.** The even outputs of block `2n` are half of
  block `n` plus the transform of the upper powers, the odd ones a twisted transform:
  `2 F(n) + n` ladders either way. No saving; the blocks under the top stay 45 to 48%.
- **More endomorphism on G1.** Its ring is `Z[omega]`: sixth roots of unity only, so no
  free twiddle in a power-of-two domain and no split past two 128-bit halves. 128
  doublings a chain is the floor.
- **`psi^3` on G2: a real saving.** `psi` acts as `x` and `r = x^4 - x^2 + 1`, so `x^6 =
  -1` and `x^3` is a primitive fourth root of unity mod `r`: multiplying a G2 point by
  the twiddle `i` is three `psi` (22 ns), not a ladder. Then radix 4 on G2 is `A = [v^2]
  x1`, `P = [v] x2`, `Q = [v^3] x3`, `B = P + Q`, `C = +-psi^3(P - Q)`: three single
  ladders where radix 2 runs four, and the pass whose twiddles are only 1 and `i` is
  free. 25% of the G2 ladders (radix 8 the same way: 30%). Derived here, not tested;
  the sign of `psi^3` against `w^(n/4)` is a constant to pin with a test.
- **Inversion rounds.** A G1 radix-4 call runs 464 rounds for 128 steps at p19 (one
  doubling round, then one addition round per nonzero digit of the busiest sum). The
  digits are public and the table entries do not depend on the running sum, so a step's
  entries can be summed among themselves in earlier rounds: 2 rounds a step, 264 a call
  (G2: 134 against 232). Four times the batch divides it again on G1 (tables go from L2
  to L3, 1.5 ns more an addition); G2's tables are too wide for that.

So floor (b) for prepare is: G1 field work x 0.974, G1 rounds 264 a call at a quarter of
the calls, G2 ladders x 0.75 at 134 rounds a call. Everything in it uses public scalars
and variable-time recoding, which prepare and setup are allowed.

## Floors per command

Times in ms unless marked s. "Hidden" means the chain runs beside the compute at the
floor and adds wall only through the core it takes. Ratio and headroom are p19, against
(a) unless the row says otherwise.

### new

| segment | p16 meas | p16 floor | p19 meas | p19 floor | bound, roof | arithmetic (p19) |
|---|---|---|---|---|---|---|
| write | (in CLI) | 76 | (in CLI) | 611 | I/O, page-cache write | 302 MB / 494 MB/s |
| first challenge hash | 35.5 | 34 | 275.5 | 275 | latency, serial BLAKE2b | 302 MB / 1.10 GB/s, hidden beside the write |
| CLI | 120 | 80 | 1,620 | 610 | I/O | ratio 2.7, headroom 1.0 s |

### contribute (secret scalars, constant-time floor)

| segment | p16 meas | p16 floor | p19 meas | p19 floor | ratio | headroom | bound, roof | arithmetic (p19) |
|---|---|---|---|---|---|---|---|---|
| decode | 1.9 | 1.9 | 26.4 | 26 | 1.0 | 0 | bandwidth, 12 GB/s 1T stream | 302 MB |
| subgroup check | 251.9 | 54 | 1,919.4 | 411 | 4.7 | 1,508 | compute, IFMA insert | 2.10 M G1 x 6 windows x 15.7 ns + 0.52 M G2 x 8 x 36.4 ns + folds |
| key scale | 4,357.4 | 1,256 | 34,922.8 | 10,050 | 3.5 | 24,870 | compute, IFMA ladder + scalar inversion | 2,097,151 x 3.33 us + 524,289 x 5.85 us |
| encode | 4.9 | 3 | 37.6 | 25 | 1.5 | 13 | bandwidth | 6.3 M coordinates out of Montgomery, 453 MB |
| response hash | 22.2 | 17 | 175.1 | 137 | 1.3 | 38 | latency, BLAKE2b | 151 MB / 1.10 GB/s, hidden |
| read back, encode | 6.5 | 3 | 49.9 | 25 | 2.0 | 25 | bandwidth | |
| next-challenge hash | 44.6 | 34 | 351.2 | 275 | 1.3 | 76 | latency, BLAKE2b | 302 MB / 1.10 GB/s, hidden |
| write | 77.8 | 76 | 1,556.9 | 611 | 2.5 | 946 | I/O | 302 MB / 494 MB/s, hidden |
| CLI, s | 4.91 | 1.35 | 37.35 | 10.7 | 3.5 | 26.6 | compute | scale + check + 0.15 for the hidden chains' core |

Floor (b) is (a): `[first tau^i] P_i` over unrelated points shares nothing between
ladders, and the constant-time schedule is already at 170 rounds a batch.

### beacon (public scalars)

Same segments as contribute, same measured times (CLI 4.82 / 37.40 s). The key scale
may stay variable time: (a) today's schedule, 262,143 x 3.37 + 65,537 x 4.90 us = 1.20 s
and 9.63 s; (b) 2.6 and 4.5 us a ladder, 0.98 s and 7.8 s. CLI floor (a) 1.3 / 10.3 s,
(b) 1.07 / 8.5 s; p19 ratio 3.6 / 4.4, headroom 27.1 / 28.9 s.

### verify, unprepared

| segment | p16 meas | p16 floor | p19 meas | p19 floor | ratio | headroom | bound, roof | arithmetic (p19) |
|---|---|---|---|---|---|---|---|---|
| decode | 1.8 | 1.8 | 14.9 | 15 | 1.0 | 0 | bandwidth | |
| uncompressed encode | 9.1 | 3 | 156.3 | 25 | 6.3 | 131 | bandwidth | 6.3 M coordinates; the measured figure includes the probe's copy |
| next-challenge hash | 44.0 | 34 | 351.3 | 275 | 1.3 | 76 | latency, BLAKE2b | the command's longest serial chain |
| 32-bit MSMs (a) | 486.1 | 94 | 3,967.5 | 750 | 5.3 | 3,220 | compute | today's 10-window plan: 64 G1 x 7.0 ms + 16 G2 x 18.7 ms |
| 32-bit MSMs (b) | | 41 | | 327 | 12 | 3,640 | compute | c 11, 3 windows, no endomorphism: 64 x 3.2 ms + 16 x 7.6 ms |
| first challenge hash | 35.5 | 34 | 275.5 | 275 | 1.0 | 0 | latency, hidden | |
| CLI, s (b) | 0.66 | 0.065 | 4.56 | 0.50 | 9.1 | 4.06 | compute | MSMs + encode + two hash threads' 0.55 core-s over 4 cores |

A G1 2^16 chunk, (b): 3 x (65,535 x 15.7 ns + 1,024 x 43 ns) = 3.2 ms against 30 to 33
measured; G2 3 x (65,535 x 36.4 + 1,024 x 141) = 7.6 ms against 117 to 119.

### prepare phase2 (public scalars)

| segment | p16 meas, s | p16 (a) | p16 (b) | p19 meas, s | p19 (a) | p19 (b) | ratio (a) | headroom (a) / (b), s |
|---|---|---|---|---|---|---|---|---|
| group iFFT, tauG1 | 20.49 | 6.39 | 4.49 | 184.59 | 52.9 | 41.8 | 3.5 | 131.7 / 142.8 |
| group iFFT, tauG2 | 19.16 | 5.08 | 3.46 | 170.33 | 42.7 | 30.0 | 4.0 | 127.6 / 140.3 |
| group iFFT, alpha | 9.84 | 2.98 | 2.09 | 92.56 | 24.9 | 19.7 | 3.7 | 67.7 / 72.9 |
| group iFFT, beta | 9.55 | 2.98 | 2.09 | 92.56 (taken as alpha) | 24.9 | 19.7 | 3.7 | 67.7 / 72.9 |
| subgroup checks, 4 sections | 0.259 | 0.055 | 0.055 | 1.433 | 0.35 | 0.35 | 4.1 | 1.1 |
| copy, decode, encode, write | noise | 0.06 | 0.06 | noise | 0.5 | 0.5 | | 906 MB / 494 MB/s on one thread, hidden |
| CLI, s | 60.46 | 17.5 | 12.2 | 544.55 | 146 | 112 | 3.7 | 398 / 432 |

All compute bound; a 2^20 G1 block is 100 MB a pass, 2 to 8 ms at 12 to 50 GB/s against
seconds of ladders a pass. Arithmetic, p19:

- G1 (a): 3.442 G dbl x 13.2 + 1.838 G add x 14.3 + 45.1 M + 312.4 M table ops + 360.6 M
  endo = 76.3 s; 9.967 M inversion rounds x 2.6 us = 25.9 s; 29.36 M pairs x 17.1 ns =
  0.5 s. Total 102.7 s, split by the trace's section shares (tauG1 51.5%, alpha and
  beta 24.25% each).
- G2 (a): 559.8 M dbl x 34.3 + 357.2 M add x 36.0 + tables + 205.2 M `psi` = 35.7 s;
  2.511 M rounds = 6.5 s; 9.44 M pairs x 46.3 ns = 0.4 s. Total 42.7 s.
- G1 (b): 76.3 x 0.974 + 2.7 (L3 gathers) + 21,476 / 4 calls x 264 rounds x 2.6 us =
  3.7, + 0.5 = 81.2 s.
- G2 (b): 35.7 x 0.75 + 10,832 x 0.75 calls x 134 rounds x 2.6 us = 2.8, + 0.4 = 30.0 s.

The inversions are 32.4 s of floor (a), 22%, where they are 3 to 6% today. The baseline
note's "about 15 s" divides by 8 threads; the scalar all-thread factor is 3.89.

### verify, prepared (the unprepared part above, plus the Lagrange check)

| part, 4 sections summed | p16 meas | p16 floor | p19 meas | p19 floor | ratio | headroom | arithmetic (p19) |
|---|---|---|---|---|---|---|---|
| decode | 8.3 | 8 | 80.0 | 80 | 1.0 | 0 | bandwidth |
| raw 32-bit MSMs | 358.3 | 44 | 2,699.1 | 315 | 8.6 | 2,384 | 3 windows a block: 4.2 M G1 x 3 x 15.7 ns + 1.05 M G2 x 3 x 36.4 ns + buckets |
| Fr NTT | 80.1 | 5 | 583.3 | 56 | 10 | 527 | 49 M butterflies x 1.15 ns (IFMA, 5 limbs) |
| subgroup checks | 658.4 | 159 | 3,397.7 | 795 | 4.3 | 2,603 | 5 windows a point at 2^19 and up, 8 below 2^17, + folds + 64 point tests a block |
| Lagrange full MSMs | 1,067.7 | 309 | 6,103.8 | 2,088 | 2.9 | 4,016 | 2 GLV entries a base, 9 or 10 windows: 2^20 G1 0.31 s, 2^19 G2 0.39 s, blocks summed |
| Lagrange check | 2,173 | 519 | 12,864 | 3,251 | 4.0 | 9,613 | compute; tauG1 970, tauG2 1,251, alpha and beta 515 |
| CLI, s | 2.94 | 0.59 | 17.59 | 3.83 | 4.6 | 13.8 | check + the unprepared part's 0.50 |

No better algorithm: one side of `sum r_i [tau^i] = sum NTT(r)_j L_j` has full-width
scalars whatever the randomness, and the full side is the Lagrange one.

### truncate

| | p16 meas | p16 floor | p19 meas | p19 floor | bound | arithmetic |
|---|---|---|---|---|---|---|
| CLI, s | 0.23 | 0.23 | 5.92 | 1.83 | I/O, page-cache write | 113 MB and 906 MB / 494 MB/s; ratio 1.0 and 3.2, headroom 0 and 4.1 s |

### groth16 setup (public scalars)

| stage | p16 meas, s | p16 floor | p19 meas, s | p19 floor (a) | p19 (b) | ratio (a) | headroom (a) | arithmetic (p19) |
|---|---|---|---|---|---|---|---|---|
| constraints: Lagrange read, range and subgroup check, r1cs walks | 0.2 | 0.055 | 1.3 | 0.35 | 0.35 | 3.7 | 0.95 | 3 x 2^19 G1 x 5 x 15.7 ns + 2^19 G2 x 5 x 36.4 ns + folds = 0.31; walks 0.015 (measured alone); decode 0.02 |
| C | 0.3 | 0.087 (b 0.05) | 1.9 | 0.665 | 0.39 | 2.9 | 1.24 | ladder field ops 0.343 + 119,593 rounds x 2.6 us = 0.311 + 698,043 unit adds x 15.7 ns; (b) 52 tasks x 264 rounds |
| IC | 0.0 | 0.003 | 0.1 | 0.017 | 0.017 | | | one MSM, 48,682 bases |
| A, B1, B2 | 0.0 | 0.002 | 0.3 | 0.013 | 0.013 | | | 143,005 + 141,947 G1 unit adds x 15.7 ns, 141,947 G2 x 36.4, normalisation |
| H copy, H hash points | 0.0 | 0.002 | 0.2 | 0.015 | 0.015 | | | 2^19 affine differences x 11.3 ns, 50 MB copied |
| csHash | 0.0 | 0.023 | 0.1 | 0.177 | 0.177 | | | latency: 195 MB / 1.10 GB/s, hidden on its own thread |
| zkey write | | 0.053 | | 0.42 | 0.42 | | | I/O: 208 MB / 494 MB/s, hidden |
| CLI, s | 0.65 | 0.17 (b 0.13) | 4.44 | 1.2 | 0.93 | 3.7 | 3.2 (b 3.5) | compute + 0.15 for the hidden chains |

A, B1, B2 and IC read 0.1 s each at 0.1 s resolution against 13 and 17 ms of floor:
unresolved, not a finding. They need ms timing before anyone looks at them.

### zkey contribute (secret scalar, constant-time floor) and zkey beacon (public)

| segment | p16 meas | p16 floor | p19 meas | p19 floor | ratio | headroom | arithmetic (p19) |
|---|---|---|---|---|---|---|---|
| decode | 0.5 | 0.5 | 4.1 | 4 | 1.0 | 0 | bandwidth |
| subgroup check | 65.0 | 14 | 393.1 | 91 | 4.3 | 302 | 825,893 x 6 windows x 15.7 ns + folds |
| key scale, contribute | 1,124.0 | 346 | 9,329.0 | 2,750 | 3.4 | 6,579 | 825,893 x 3.33 us, constant time |
| key scale, beacon (a) / (b) | 1,124.0 | 293 / 270 | 9,329.0 | 2,320 / 2,150 | 4.0 / 4.3 | 7,009 / 7,179 | one scalar, so 176 rounds a batch already: 2.36 + 0.45 us; (b) 2.6 us |
| write | (overlapped) | 53 | (overlapped) | 420 | | | I/O, hidden |
| CLI contribute, s | 1.28 | 0.37 | 9.85 | 2.95 | 3.3 | 6.9 | |
| CLI beacon, s (a) / (b) | 1.28 | 0.31 / 0.29 | 9.78 | 2.5 / 2.35 | 3.9 / 4.2 | 7.3 / 7.4 | |

### zkey verify r1cs

| stage | p19 meas, s | p19 (a) | p19 (b) | arithmetic |
|---|---|---|---|---|
| setup again: constraints, IC, C, A, B1, B2, H hash | 3.9 to 4.1 | 1.06 | 0.79 | the setup rows above without the write |
| L and H checks, final key's subgroup check | 1.3 to 1.4 | 0.59 | 0.36 | (a) 2 full MSMs over 2^19 = 0.31, 2 over 301,605 = 0.18, check of 825,893 points 0.09; (b) 128-bit random scalars, one entry a base: 0.16 + 0.10 + 0.09 |
| exact, CLI | 5.41 | 1.7 | 1.2 | ratio 3.2 / 4.5, headroom 3.7 / 4.2 s |
| random: A, B1, B2 as MSMs over 2^19 Lagrange bases | 2.0 to 2.2 | 0.70 | 0.70 | 2 x 0.154 (G1) + 0.388 (G2), full-width scalars on the Lagrange side |
| random, CLI | 7.33 | 2.4 | 1.9 | ratio 3.1 / 3.9, headroom 4.9 / 5.4 s |

p16: exact 0.90 s measured against 0.25 (a) and 0.17 (b); random 1.24 against 0.35 and
0.27. On these circuits the random check cannot beat the exact one: A, B1 and B2 are all
unit coefficients, 13 ms of floor to compose against 0.70 s of MSMs.

## Ranking by absolute headroom, p19

Measured minus floor (a), one run of the pipeline; (b) in brackets where it differs.

| # | segment | command | measured, s | floor, s | headroom, s | ratio |
|---|---|---|---|---|---|---|
| 1 | group iFFT tauG1 | prepare | 184.6 | 52.9 (41.8) | 131.7 (142.8) | 3.5 |
| 2 | group iFFT tauG2 | prepare | 170.3 | 42.7 (30.0) | 127.6 (140.3) | 4.0 |
| 3 | group iFFT alpha | prepare | 92.6 | 24.9 (19.7) | 67.7 (72.9) | 3.7 |
| 4 | group iFFT beta | prepare | 92.6 | 24.9 (19.7) | 67.7 (72.9) | 3.7 |
| 5 | key scale | beacon | 34.9 | 9.6 (7.8) | 25.3 (27.1) | 3.6 |
| 6 | key scale | contribute | 34.9 | 10.05 | 24.9 | 3.5 |
| 7 | 32-bit MSMs, twice in the pipeline | verify, verify prepared | 7.9 | 1.5 (0.65) | 6.4 (7.3) | 5.3 (12) |
| 8 | key scale | zkey beacon | 9.3 | 2.3 (2.15) | 7.0 (7.2) | 4.0 |
| 9 | key scale | zkey contribute | 9.3 | 2.75 | 6.6 | 3.4 |
| 10 | truncate | truncate | 5.9 | 1.8 | 4.1 | 3.2 |
| 11 | Lagrange full MSMs | verify prepared | 6.1 | 2.1 | 4.0 | 2.9 |
| 12 | C section, three commands | setup, zkey verify x2 | 6.1 | 2.0 (1.2) | 4.1 (4.9) | 3.0 (5.2) |
| 13 | subgroup checks | contribute, beacon | 3.8 | 0.8 | 3.0 | 4.7 |
| 14 | constraints stage, three commands | setup, zkey verify x2 | 3.9 | 1.05 | 2.85 | 3.7 |
| 15 | subgroup checks | verify prepared | 3.4 | 0.8 | 2.6 | 4.3 |
| 16 | raw 32-bit MSMs | verify prepared | 2.7 | 0.3 | 2.4 | 8.6 |
| 17 | L and H checks, twice | zkey verify x2 | 2.7 | 1.2 (0.7) | 1.5 (2.0) | 2.3 (3.8) |
| 18 | A, B1, B2 as MSMs | zkey verify random | 2.1 | 0.7 | 1.4 | 3.0 |
| 19 | subgroup checks | prepare | 1.4 | 0.35 | 1.1 | 4.1 |
| 20 | new | new | 1.6 | 0.6 | 1.0 | 2.7 |
| 21 | subgroup checks | zkey contribute, zkey beacon | 0.8 | 0.2 | 0.6 | 4.3 |
| 22 | Fr NTT | verify prepared | 0.6 | 0.06 | 0.5 | 10 |
| 23 | serial BLAKE2b, all commands | contribute, beacon, verify x2 | 1.8 | 1.4 | 0.4 | 1.3 |

Rows 1 to 6, 8, 9 and 12 are one kernel, `batch::mul_sums_in`: 463 s of the pipeline's
501 s of headroom at (a), 500 of 538 at (b).

p16, headroom (a) in s: iFFT tauG1 14.1, tauG2 14.1, alpha 6.9, beta 6.6, key scale
beacon 3.15 and contribute 3.10, zkey beacon 0.83, zkey contribute 0.78, verify's MSMs
0.39 twice, Lagrange full MSMs 0.76, subgroup checks in verify prepared 0.50, raw MSMs
0.31, C 0.21 three times. The same order as p19; nothing is flat in n, so no fixed cost
moves up at the small size.

## Near floor, leave alone

- Decode everywhere (11 to 20 GB/s, a DRAM stream).
- The first challenge hash: the blake2 crate at 1.10 GB/s is BLAKE2b's serial rate.
- `Transcript`'s hashes: 1.28x over the blake2 crate, 0.4 s in the whole pipeline, and
  hidden behind compute once the compute shrinks only if they move off the calling
  thread (the response hash is in line between `KeyScale` calls today).
- `new` and `truncate` at p16, contribute's encode and read back, the r1cs walks, H copy.
- The group FFT's operation count on G1: within 3% of the best radix.

## Over 3x, one hypothesis each

- **Group iFFT, all sections (3.5 to 4.0x), key scales (3.4 to 4.0x), C (2.9x, 4.9x at
  b).** Scalar Fq: 7.05 ns a mul all-thread against 1.7 a lane. `batch.rs` has no vector
  path; the model already explains today's time (field ops 8.4 us, adds 0.8, inversions
  1.0 of the 11.3 us a G1 ladder). At the floor the scalar inversion is the next wall:
  22% of prepare, 30% of a G1 key scale, 47% of C.
- **C's rounds.** 119,593 rounds for 52 tasks, 2,300 a task: a 16-term sum takes one
  addition a round, so the busiest sum of 4,096 terms sets the count. 0.31 s of C's 1.9
  today already, before any kernel work.
- **tauG2 (4.0x at a, 5.7x at b).** As above, plus radix 2 pays a ladder for every
  twiddle `v i` that `psi^3` gives for 22 ns.
- **Subgroup checks (4.1 to 4.7x), setup's constraints stage (3.7x).** `subgroup.rs`
  fills through `field::bls12_381::fill::BucketFill`, the scalar fill; the IFMA fill is
  in the msm crate, which the field crate cannot call.
- **32-bit MSMs (5.3x at a, 12x at b), raw MSMs in the Lagrange check (8.6x).** The plan
  is sized for 129-bit halves: 10 windows reduced for 3 live, two ranges, an endomorphism
  image built for every base. Stale measurement (item 3 at the top), but the plan is
  the same on main.
- **Fr NTT in the Lagrange check (10x).** Scalar Fr at `900a74dd`. `e0c16588` added the
  IFMA transform for the prover's coset NTT; whether `C::ntt_forward` reaches it was
  not checked.
- **verify's uncompressed encode (6.3x, 0.13 s).** The probe copies each chunk; likely
  a probe cost, not the CLI's.
- **truncate at p19 (3.2x).** 906 MB written at 153 MB/s right after `cer.sh` copied the
  906 MB input: dirty-page throttling to the volume's writeback rate. p16 runs at 491
  MB/s, the unthrottled figure. A benchmark artefact unless a user's disk does the same.
- **setup, zkey verify (3.1 to 3.7x whole).** C and the constraints stage are about 70%
  of setup and 60% of zkey verify.

## What the floors say to do, in order

1. An IFMA path for `mul_sums_in` (lane-layout running sums and tables, the doubling
   round as a straight vector loop, compacted addition rounds). It is rows 1 to 6, 8, 9
   and 12: 463 s of 501 at p19.
2. In the same change or right after: two rounds a step (sum a step's table entries
   ahead of time), because the inversion is 22 to 47% of what remains. Applies to
   public scalars only; contribute needs the regular recoding of assumption 5 instead.
3. `psi^3` radix 4 for G2: about 10 s more at p19, small code.
4. Size the 32-bit MSM plans by the scalars' bit length (7.3 s over the pipeline at b),
   after re-measuring verify on main.
5. Move the subgroup check's fill onto the IFMA fill: 8 s over the pipeline.

Not worth time: hashing, decode, encode, `new`, the FFT's radix on G1, side-by-side
blocks (a RAM question, as the baseline says).

## Intrinsics still missing

- An IFMA affine doubling and addition in the ladder's shape: lane compaction and table
  gather per addition, tables in L2 and L3. Assumption 2 carries 10% of every ladder
  floor.
- Fq inversion alternatives against ark's 9.72 us, and a constant-time one. Assumption 4
  is the largest single term left at the floor.
- IFMA add and sub all-thread (0.18 ns is derived, not measured).
- L2 stream rate for the constant-time table scan (70 GB/s a core is the 12-09 figure
  at 1 MiB, one thread).
- Page-cache write of 300 to 900 MB with no dirty backlog, and through `write` in
  chunks as the CLI does, not one `std::fs::write`.
- The MSM, subgroup and NTT segments of verify, verify prepared, setup and zkey verify
  re-timed on main, and setup's A, B1, B2 and IC at ms resolution.
