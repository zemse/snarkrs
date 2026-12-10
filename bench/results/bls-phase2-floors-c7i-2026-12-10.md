# BLS12-381 ceremony phase 2 on a c7i.2xlarge: floors per segment and headroom, 2026-12-10

Phase 2 of the intrinsic workflow for `groth16 setup`, `zkey contribute`, `zkey beacon` and
`zkey verify r1cs` (exact and `--check=random`): a floor per segment from the counts and
segment times in `bls-phase2-c7i-2026-12-10.md` (source `1151ba78`), then the ranking by
absolute headroom. Analysis only, nothing was run. Measured numbers are that file's warm
medians, 8-thread pool; js19 is `js_16x16_d32` (unit coefficients), s19 the synthetic 480k
circuit (general coefficients in A and B). Op counts were checked against `setup.rs`
(`Prepared::run`, `compose`, `combine_sections`), `bls.rs` (`compose`, `msm`),
`contribute.rs` (`reduce`, `check_l_section`, `check_h_section`), `ifma/ladder.rs` and
`subgroup.rs`.

Two floors where they differ:

- **(a)** the algorithm and schedule the code has today, on today's best kernels at their
  roof (IFMA lanes, the IFMA fill, the constant-time safegcd).
- **(b)** the best algorithm I know for the job on the same kernels. Stated per segment;
  where I know nothing better, (b) is (a).

## Result

One run of each command, s. Floors include the output fsync.

| command | js19 meas | (a) | (b) | s19 meas | (a) | (b) | s19 ratio (a) / (b) |
|---|---|---|---|---|---|---|---|
| groth16 setup | 3.24 | 1.55 | 0.78 | 21.95 | 15.9 | 11.4 | 1.4 / 1.9 |
| zkey contribute | 4.55 | 3.35 | 2.90 | 7.14 | 5.67 | 3.49 | 1.3 / 2.0 |
| zkey beacon | 3.52 | 2.87 | 2.35 | 5.89 | 5.14 | 2.82 | 1.1 / 2.1 |
| zkey verify, exact | 3.93 | 1.16 | 1.05 | 21.70 | 14.1 | 11.5 | 1.5 / 1.9 |
| zkey verify, random | 5.58 | 2.20 | 1.84 | 13.53 | 6.36 | 5.13 | 2.1 / 2.6 |
| all five | 20.82 | 11.1 | 8.9 | 70.21 | 47.2 | 34.3 | 1.5 / 2.0 |

p16, (a): setup 0.44 against 0.17 (js16) and 2.83 against 1.99 (s16); contribute 0.57 and
0.73 against 0.40 and 0.51; beacon 0.42 and 0.55 against 0.33 and 0.44; exact 0.63 and 2.93
against 0.16 and 1.76; random 0.88 and 2.00 against 0.32 and 0.85. Every per-unit figure
below holds at p16 (the trace found nothing flat in n), so p16 is p19 scaled.

What the floors say, before the tables:

1. **The largest segment is the closest to its floor.** Compose on general coefficients is
   41.7 s of s19's 70.2 and sits at 1.36x of (a) and 1.67x of (b). Per-sum ladders are the
   right algorithm; nothing I know cuts its group operations by more than a fifth.
2. **The over-3x segments are all small kernels still on scalar Fq**: the subgroup check
   (5.0 to 6.2x), the H hash (11x), the H check's differences and NTT (11 to 20x), the L
   check's plan (5.4x). Together 8.7 s of headroom on s19 and 7.6 on js19, most of js19's.
3. **The fsync is at the device's rate and is 6.5 s of s19's headroom at (b)**: it only has
   to stop waiting for the compute to finish.
4. **Both key scales are near floor**: public 1.14x, constant time 1.33x (1.18x once the
   round's inversion is the safegcd).

## Assumptions the floors rest on

1. **IFMA Fq mul and sqr: 1.75 ns a lane of wall over the pool.** The measured 5.94 ns a
   lane on one thread is the two-port roof (147 cycles a vector at about 3.1 GHz); at the
   measured all-core AVX-512 clock, 2.69 GHz, that is 6.83 ns a lane a core, and four cores
   give 1.71. Hyperthreads share the two ports, so usable parallelism is 4. Load bearing:
   the one-thread figure was taken at 3.1 to 3.2 GHz. If it was already at 2.69, the roof
   is 1.49 ns and every compute floor here drops 15%. Measured all-thread is 1.7 to 2.3.
   The 12-10 ceremony floors used 1.7 (reached through a 2.8 GHz guess), so their IFMA
   terms move 3%; the prover floors' 1.44 (3.2 GHz) move 22%. IFMA add and sub 0.2 ns,
   derived, not measured.
2. **A shared inversion is 0.78 us of wall a round**: the constant-time safegcd at 6.2 us a
   thread with all eight busy. The Fermat chain the secret ladder runs today is taken as
   3.2 us of wall a round (3.5 x 3.65 us on one thread, times the 2.0 all-thread factor of
   the raw Fq mul, over 8); its all-thread time is not measured.
3. **Per-op costs** (table below) count multiplications off `ladder.rs`: `push` is one
   chain product, `pop` two chain products, the quotient, `lambda^2` and `lambda (x - x3)`,
   and a doubling lane adds `x^2`. A group of eight with any doubling lane squares all
   eight, so in compose (mixed groups, 96% of them) an addition pays the doubling's price;
   in a key scale every lane does the same operation and an addition is 6.
4. **Table gathers**: 1.5 ns an addition with a task's tables in L2, 2.5 in L3 (G2: 3 and
   5, rows twice as wide). From the 12-09 row-gather figures, not measured in the ladder.
5. **The trace's per-point ladder times, not the quoted kernel figures, are "measured".**
   The brief's 3.61 us (public) and 4.40 (constant time) are above what `zkey beacon` and
   `zkey contribute` measure in the command, 2.92 and 4.30; I use the command's.
6. **MSM plan**: the window that minimises `windows x (entries x insert + 2^(c-1) x
   reduction)` for the scalars' real length, one range a window, tables past 2 MiB paying
   the L3 gather.
7. **Serial BLAKE2b is 1.10 GB/s** and csHash (195 MB on js19, 281 on s19) runs beside the
   compute at the floor: 0.18 and 0.26 s, under every command's compute floor, so hidden.
8. **The EBS volume writes 180 MB/s sustained** (s19's own tails: 429 MB in 2.28 to 2.47
   s). Weakest intrinsic here: the same tails at 208 MB are 0.60 to 0.78 s (270 to 350
   MB/s) while `dd conv=fsync` of those bytes took 1.56 s. The (b) fsync floors use 180.
   Since measured, and wrong (`3f6bca4`): the gp3 volume is provisioned at 125 MiB/s and
   sustains 131 MB/s, with a burst bucket of about 125 MiB that drains at 510 to 550 MB/s
   and refills within a second of idle; (429 MB less the bucket) / 131 MB/s is the 2.27 s
   tail. The baseline's wait was in the writer's `close`, not the stage's fsync. With
   writeback started every 8 MiB from a helper thread the stage's fsync is 1.5 to 5 ms in
   every p19 command, under the (b) floors below, because the last chunk goes out at the
   burst rate.
9. Everything is in the page cache and no command is near the RAM limit (peak 2.0 GiB of
   15), so no floor here trades RAM.
10. Formats, bytes and csHash are fixed: every output equals snarkjs' byte for byte.
11. The (b) figures for compose assume the synthetic circuit's shape carries to real ones:
    3 A and 3 B terms a constraint on nearby wires. A real circuit sits between js and s.

## Per-op floor costs, wall ns over the pool

| op | arithmetic | floor | measured |
|---|---|---|---|
| G1 ladder lane, doubling (or any lane of a mixed group) | 5M + 2S = 7 x 1.75, 8 add 1.6 | 13.9 | 15.5 in the beacon's key scale |
| G1 ladder lane, addition in a pure group | 6 x 1.75 + 1.6, + gather 1.5 | 13.6 | |
| G1 slope step, eight lanes | 8 x 13.9 | 111 | 139 all in (key scale), 213 to 224 (compose) |
| G2 ladder lane, doubling | 17 Fq mul 29.8, Fq adds 6 | 35.8 | |
| G2 slope step | 8 x 35.8 | 286 | 536 to 546 all in (compose) |
| inversion round | safegcd, 6.2 us / 8 | 780 | Fermat about 3,200 (secret ladder) |
| G1 insert (IFMA fill) | 5M + 1S 10.5, adds 1.6, layout 1.5, inversion 0.8 | 14.4 | 120 to 125, scalar `BucketFill` |
| G2 insert | 15 Fq mul 26.3, adds 5.4, layout 3, inversion 0.8 | 35.4 | 369 to 380 |
| bucket reduction, G1 / G2 | 24 x 1.75 + 2.8; 68 x 1.75 + 28 | 45 / 147 | 360 / 1,202 scalar |
| general XYZZ addition (fold), G1 / G2 | 14 x 1.75 + 3; 42 x 1.75 + 9 | 27.5 / 82.5 | 209 / 704 scalar |
| affine difference, batched | 6 x 1.75 + 1.6 + 0.8 | 12.9 | |

Ladders, us a point: public G1 `127 x 13.9 + 41 x 13.6 + table 0.10 + 176 rounds x 0.78 /
1024` = 2.56 (measured 2.92, 1.14x). Constant time `128 x 13.9 + 67 x 12.1 + table 0.10 +
66 scans x 5 ns + 33 endomorphism products + 203 rounds x 0.78 / 1024` = 3.23 (measured
4.30, 1.33x; its additions carry no gather, the scan stands in for it); with today's Fermat
round, 3.70. The scan is 1 KiB a lookup from L2 at 70 GB/s a core plus the
transpose.

Subgroup check, a block of 2^19 (64 bits, c 13, 5 windows, as `shape` picks): G1 `524,288
x (5 x 14.4 + 5.3 on-curve + 1) + 5 x 16,384 x 27.5 + 65 point tests` = 44 ms (measured
217 to 220, 5.0x); G2 `524,288 x (5 x 35.4 + 12.3 + 1) + 5 x 16,384 x 82.5 + tests` = 108
ms (measured 668, 6.2x). 2^18: 23 and 58. 2^16: 7.2 and 18.4.

MSMs at the floor, ms: full width over 2^19, G1 142 (c 15, 9 windows; measured 268 to
274) and G2 377 (c 13; measured 632 to 636); 127-bit scalars, one entry a base, 2^19 G1 74
(measured 185 to 195 at 1.33 entries; 97 at the floor with 1.33); 32-bit over 2^18, 11.4
(c 11, 3 windows).

## Question 1. Is per-sum batched-affine ladders the right algorithm for compose?

Yes. G1 lane operations per ladder term (its share of the sum's doublings, its additions,
its table), full-width coefficients, `k` terms a sum, `b` terms a base:

| method | A, B1 (k 3) | C (k 6) | k 16 |
|---|---|---|---|
| today: Straus, wNAF 5, GLV, a table a term: `127/k + 42.7 + 8` | 93.0 | 71.9 | 58.6 |
| Pippenger per output, best window: `(W (2k (1 - 2^-c) + 2^c) + 127) / k` | 224 (c 2) | 154 (c 3) | 100 (c 4) |
| per base, pre-doubled bases, NAF digits: `127/b + 85.3` | 106 (b 6) | 128 (b 3) | |
| Straus with a base's table shared by its terms, wNAF 6: `127/k + 36.6 + 16/b` | 81.6 (b 6) | 63.1 (b 3) | |
| as above, a sum split in two at 2^64 (comb), A and B1 in one batch: `63/k + 64/b + 42.7 + 16/b` | 77.0 | 79.8 | |

The trace's own figures match the first row: 64.4 operations a term on s19's C before its
8 table operations, 84 on A.

- **A Pippenger per output loses by 2.1 to 2.4x at 3 to 6 terms** and still by 1.7x at 16.
  It passes Straus near 200 terms a slot (c 7: 47.7 a term at 256), which is where
  `MULTIEXP_MIN_TERMS` already is.
- **A sparse matrix times the Lagrange basis is what compose is**: one row a signal, one
  column a constraint. Summing by column (pre-doubled bases) has the same cost by
  transposition and worse constants here, because a column holds as few terms as a row.
  One MSM over the Lagrange bases gives only a random combination of a section's points,
  which is the random check's `combine_sections`, not a setup.
- **Grouping by shared base is worth 12% on C and 17% on A and B1**, as rows 4 and 5: a
  constraint's base feeds 3 A terms (6 with B1's), so its table can be built once, which
  also pays for a wider window. It needs a base's terms in one batch; the synthetic
  circuit's are (wires within 64), a real one's are not guaranteed to be. G2: 12%.
- **Not on these inputs, likely the largest lever on a real circuit: merge the terms of a
  slot that carry the same coefficient.** `k P + k Q` is one ladder term on `P + Q`. A
  squaring constraint has A equal to B, so every signal in it puts `k [beta L_j]` and `k
  [alpha L_j]` in its C slot with one `k`; a Poseidon S-box (`x^2`, `x^4`, `x^5` on one
  linear combination) repeats `k` three times in C and twice in B1 and B2. That would take
  a third to a half of C's ladder terms there. Zero on js (unit) and on the synthetic
  circuit (A and B on different wires). Untested, and the probe does not count it yet.

So floor (b) for compose is today's algorithm with: a base's tables shared (lane
operations x 0.88 on C and B2, x 0.83 on A and B1), batches cut by list length so a round
holds 1,024 live lanes (rounds from 618,203 to about 180,000 on s19's C), and the unit and
per-sum additions on the IFMA fill. Coefficients of unit weight on C are already additions.

Where compose's 213 to 224 ns a slope step goes against the key scale's 139, s19's C, in
ns a step at today's kernel speed: tables are 12% of the operations against 5% (10),
618,203 rounds for 300 live lanes each against 1,024 (14), additions paying the square in
mixed groups (10), tables of 8 MiB a task in L3 (5), 959,024 unit and per-sum additions
on scalar XYZZ at 151 ns (6), decode, split and recode per term (6). That is 51 of the
85; the rest is not explained by anything counted here.

## Question 2. zkey verify: exact against random, and a cheaper exact check

| | js19 meas | (a) | (b) | s19 meas | (a) | (b) |
|---|---|---|---|---|---|---|
| exact, s | 3.93 | 1.16 | 1.05 | 21.70 | 14.1 | 11.5 |
| random, s | 5.58 | 2.20 | 1.84 | 13.53 | 6.36 | 5.13 |
| A, B1, B2 composed (exact) | 0.19 | 0.017 | 0.017 | 12.51 | 9.30 | 7.58 |
| A, B1, B2 combined and reduced (random) | 1.9 | 1.08 | 0.81 | 4.9 | 1.65 | 1.21 |

At the floor the order is today's: random is 2.2x faster on general coefficients, exact
1.9x faster on unit ones. The two differ only in sections 5 to 7. Composing them costs
about 1.5 us a G1 ladder term and 3.2 a G2 one at (a); the combination costs 0.8 to 1.2 s
at 2^19 whatever the circuit. They cross near 300,000 ladder terms in A and B together at
2^19, about half a general coefficient a constraint.

- **I know no deterministic check cheaper than recomputing.** Every cheaper test of `n`
  independent group elements I know is a random combination (the random check, or a
  pairing of B1 against B2), and each is a probability bound, not an identity.
- **The random check is the sound cheaper one**: under 2^-126 over the verifier's own
  coins, with no assumption. The count of non-unit A and B coefficients is known after the
  r1cs walk, before any group operation, so the cheaper of the two can be picked per run.
  That takes s19 from 21.7 to 13.5 s today and leaves js19 at 3.93.
- **What keeps the random check from going lower is csHash.** It still composes C (5.26 s
  of s19's 13.5; 3.1 to 3.9 at the floor) only because csHash hashes the initial key's C
  bytes and the final key holds `C / delta`. The L check itself needs no composed point:
  `sum_s r_s C_s` is three G1 MSMs over the tau, alpha tau and beta tau Lagrange blocks
  with the scalars `lagrange_scalars` already builds, 0.43 s at the floor. So a check that
  takes csHash on trust would be about 2.4 s on s19 at (b), and one given the initial key
  (`zkey verify init`) composes nothing. Dropping the csHash comparison is a weaker
  guarantee (the transcript is no longer tied to the circuit by this verifier), so it is
  not in any floor above.

## Question 3. Subgroup checks

Floor for one batched check of 2^19 points on the IFMA fill: **G1 44 ms, G2 108 ms**
(arithmetic above), against 217 to 220 and 668 measured. I know no better algorithm: a
pass over `B` buckets gives at most `log2 B` bits whatever the digit set (bits, or trits
against G1's factor 3), so 64 bits is 5 inserts a point at 2^13 buckets and 4 at 2^16,
where the fold and L3 take the saving back. A per-point endomorphism test is 2.1 us (G1)
and 2.4 (G2), 27x and 13x the batch.

Checks that can go without weakening a guarantee:

| check | where | why it proves nothing new | today, s19 / js19 | at the floor |
|---|---|---|---|---|
| tauG1 twice, tauG2 once, inside `bls::msm` | verify random, `combine_sections` | `LagrangeBlocks::read` checked the same mapped bytes; the two G1 MSMs even share one decoded vector | 1.11 / 1.10 s | 0.20 |
| A, B1, B2 a second time inside `bls::msm` | verify random, `reduce` | `reduce` ran `first_outside` on the same vector one line earlier | 1.05 / 0.29 | 0.18 / 0.05 |
| the H differences | verify, both checks | not a repeat: only the MSM's endomorphism needs it. A coefficient drawn below lambda (2^-127.4 against 2^-128) takes `bls::msm`'s short path, the literal sum on any point | 0.44 / 0.44 | 0.09 |

2.60 s of s19's five commands today, 1.83 of js19's. The first two rest on the file not
changing under the mapping between the two reads, which compose already assumes. Checks
that must stay, once each: the four Lagrange blocks in setup and in verify (the engines
need them and setup refuses the file otherwise), sections 8 and 9 before a key scale,
`reduce`'s own check, section 9 before its full-width MSM.

Order matters: dropping the repeats first is worth 2.6 s, moving the check to the IFMA
fill first is worth 7.4 s on s19 (6.1 on js19) and leaves the repeats 0.47 s.

Found while reading, not a floor (since confirmed by a test and fixed in `ffd930b`, security finding 38): `zkey verify` does not refuse a final key
whose L or H section holds a point outside the subgroup. Section 8 meets only 32-bit
scalars, so `bls::msm` never checks it; a section 9 point outside sends `bls::msm` to the
literal sum rather than to an error; and the ratio check is a pairing, which is blind to
a component of order prime to r. Sections 5 to 7 are covered (compared, or `reduce`).

## Question 4. The output fsync

The device needs `bytes / 180 MB/s`: 2.4 s for s19's 429 MB, which is what the commands
wait today (2.28 to 2.47 s), all of it after the pool goes idle. So (a) is the measured
time. The floor with writeback started as bytes are written (`sync_file_range` with
`SYNC_FILE_RANGE_WRITE` a chunk, the final fsync and rename unchanged) is the last chunk
alone, as long as the device's total fits inside the compute:

| command | bytes, MB | device time, s | compute floor (b), s | last chunk, MB | fsync floor (b), s | today |
|---|---|---|---|---|---|---|
| setup s19 | 429 | 2.4 | 11.1 | 41.8 (217,862 G2) | 0.24 | 2.28 |
| contribute s19 | 429 | 2.4 | 3.34 | 25.2 (2^18 G1) | 0.15 | 2.33 |
| beacon s19 | 429 | 2.4 | 2.67 | 25.2 | 0.15 | 2.47 |
| setup js19 | 208 | 0.6 to 0.8 | 0.73 | 7.6 | 0.05 | 0.78 |
| contribute, beacon js19 | 208 | 0.6 to 0.8 | 2.75, 2.20 | 25.2 | 0.15 | 0.60, 0.67 |

contribute and beacon write sections 3 to 7 (332 MB of s19's 429) before any arithmetic,
so their writeback can start at once. Two commands end I/O bound at the floor: s19's
beacon (2.4 s of device against 2.67 of compute, 0.3 s of slack) and js19's setup, where
at the `dd` rate (133 MB/s) the 208 MB would take 1.56 s against 0.73 of compute. A faster volume
is configuration, not code. The kernel's flusher needs little CPU, so overlap takes
nothing from the pool; that is assumed, not measured.

## Floors per command

Times in ms. Ratio and headroom against (a) unless the row says (b).

### groth16 setup

| segment | js19 meas | floor | s19 meas | (a) | (b) | s19 ratio | s19 headroom (a) / (b) | bound | arithmetic (s19) |
|---|---|---|---|---|---|---|---|---|---|
| r1cs walks, coefficient section | 15.7 | hidden | 100.6 | hidden | hidden | | | bandwidth | serial, 148 MB out; beside the Lagrange read, which is longer |
| Lagrange read | 1,385 | 254 | 1,375 | 254 | 254 | 5.4 | 1,121 | compute | 3 x 44 + 108, + 15 for the range check of 252 MB and the decode |
| IC | 34.7 | 17 | 319.2 | 136 | 136 | 2.3 | 183 | compute | one MSM of 480,001: 9 x (960,002 x 14.4 + 16,384 x 45 ns) = 131, + gather |
| H points | 25.4 | 20 | 25.4 | 20 | 20 | 1.3 | 5 | bandwidth | 100 MB read, 50 written |
| H hash | 188.7 | 17 | 189.5 | 17 | 17 | 11 | 172 | compute | 524,288 affine differences x 12.9 ns, decode and encode 3.7 M coordinates; csHash hidden |
| C | 634.2 | 446 (b 400) | 5,256 | 3,894 | 3,120 | 1.35 | 1,362 / 2,136 | compute | (185.6 + 23.0 table) M lanes x 13.9 = 2.89 s, gathers 124.7 M x 2.5 = 0.31, 624,763 rounds x 0.78 us = 0.49, host 0.15, endo 0.04, additions 0.01 |
| A | 43.9 | 5 | 3,237 | 2,455 | 1,950 | 1.32 | 782 / 1,287 | compute | 131.2 M lanes = 1.82 s, gathers 0.15, rounds 0.15, host 0.07, MSM slot 0.13 |
| B1 | 39.8 | 4 | 3,037 | 2,221 | 1,820 | 1.37 | 816 / 1,217 | compute | as A without the MSM slot |
| B2 (G2) | 111.1 | 8 | 6,233 | 4,628 | 3,810 | 1.35 | 1,605 / 2,423 | compute | 103.6 M lanes x 35.8 = 3.70 s, `psi` images 0.36, gathers 0.31, rounds 0.14, host 0.09 |
| stage fsync | 777 | 777 (b 50) | 2,278 | 2,278 | 240 | 1.0 | 0 / 2,038 | I/O | question 4 |
| CLI, s | 3.24 | 1.55 (b 0.78) | 21.95 | 15.9 | 11.4 | 1.4 | 6.0 / 10.6 | | |

js19's C: 25.3 M lanes x 13.9 = 0.35 s, 61,678 rounds 0.05, 814,222 unit and per-sum
additions x 14.4 ns 0.01, gathers and host 0.03. Its sums average 1.8 terms, so 70 of a
term's 112 operations are doublings and (b) is the round count alone.

### zkey contribute and zkey beacon

| segment | js19 meas | floor | s19 meas | floor | ratio | s19 headroom | bound | arithmetic (s19) |
|---|---|---|---|---|---|---|---|---|
| decode, LEM encode | 6.7 | 7 | 8.6 | 9 | 1.0 | 0 | bandwidth | |
| subgroup check | 418.7 | 75 | 484.5 | 89 | 5.4 | 395 | compute | 1,004,291 x 78 ns, + 4 chunks' folds |
| key scale, constant time | 3,524 | 2,668 | 4,317 | 3,244 | 1.33 | 1,073 | compute | 1,004,291 x 3.23 us; 0.48 s of the gap is the Fermat round |
| key scale, public | 2,421 | 2,117 | 2,924 | 2,574 | 1.14 | 350 | compute | 1,004,291 x 2.56 us |
| stage fsync, contribute | 601 | 601 (b 150) | 2,330 | 2,330 (b 150) | 1.0 | 0 / 2,180 | I/O | |
| stage fsync, beacon | 674 | 674 (b 150) | 2,472 | 2,472 (b 150) | 1.0 | 0 / 2,322 | I/O | |
| CLI contribute, s | 4.55 | 3.35 (b 2.90) | 7.14 | 5.67 (b 3.49) | 1.3 | 1.5 / 3.7 | | |
| CLI beacon, s | 3.52 | 2.87 (b 2.35) | 5.89 | 5.14 (b 2.82) | 1.1 | 0.75 / 3.1 | | |

(b) is (a) for both ladders. One scalar for every point gives the shortest addition chain
no more than 5% under `127 + 41 + 8`; a regular width-5 recoding saves 2.5% of the secret
ladder's operations and doubles its scans.

### zkey verify r1cs, beyond setup's segments

| segment | js19 meas | (a) | (b) | s19 meas | (a) | (b) | ratio (a) | bound | arithmetic |
|---|---|---|---|---|---|---|---|---|---|
| L check, 2 MSMs of 32-bit scalars | 146.7 | 26 | 26 | 225.8 | 42 | 42 | 5.4 | compute | 2 x 3 windows x 480,003 x 14.4 ns |
| H check: decodes | 23.0 | 23 | 23 | 22.7 | 23 | 23 | 1.0 | bandwidth | |
| H check: differences, normalise | 134.2 | 7 | 7 | 134.7 | 7 | 7 | 20 | compute | 524,287 x 12.9 ns |
| H check: subgroup check of the differences | 220.5 | 44 | 0 | 221.5 | 44 | 0 | 5.0 | compute | question 3 |
| H check: MSM of 128-bit scalars | 184.5 | 97 | 74 | 195.2 | 97 | 74 | 2.0 | compute | 1.33 entries a base; (b) one |
| H check: coset shift, Fr NTT | 79.5 | 7 | 7 | 81.1 | 7 | 7 | 11 | compute | 4.98 M butterflies x 1.2 ns (IFMA Fr), + 1.05 M Fr mul |
| H check: subgroup check of section 9 | 220.4 | 44 | 44 | 220.8 | 44 | 44 | 5.0 | compute | |
| H check: full-width MSM over section 9 | 274.0 | 142 | 142 | 266.4 | 142 | 142 | 1.9 | compute | |
| H check, sum | 1,136 | 362 | 296 | 1,142 | 362 | 296 | 3.2 | | |
| random: `lagrange_scalars`, 3 full-width MSMs | 1,168 | 681 | 681 | 1,179 | 691 | 691 | 1.7 | compute | 2 x 142 + 377, + 2.88 M Fr mul-adds |
| random: second check of the Lagrange bases | 1,102 | 195 | 0 | 1,108 | 195 | 0 | 5.7 | compute | question 3 |
| random: reduce A, B1, B2, first check included | 584 | 150 | 131 | 1,857 | 600 | 523 | 3.1 | compute | checks 40 + 40 + 100, MSMs 69 + 69 + 176 at one entry, decode and encode 30 |
| random: reduce's second check | 292 | 48 | 0 | 1,045 | 166 | 0 | 6.3 | compute | question 3 |
| exact, CLI, s | 3.93 | 1.16 | 1.05 | 21.70 | 14.1 | 11.5 | 1.5 | | setup's compute without the H section, + L, H, pairings |
| random, CLI, s | 5.58 | 2.20 | 1.84 | 13.53 | 6.36 | 5.13 | 2.1 | | setup's without A, B1, B2, + the rows above |

The H check has no better algorithm: one side of its identity has full-width scalars
whichever side the randomness is drawn on.

## Ranking by absolute headroom

One run of each of the five commands, s. Measured minus floor (a), (b) in brackets where it
differs.

| # | segment | where | s19 meas | floor | headroom | ratio | js19 meas | floor | headroom |
|---|---|---|---|---|---|---|---|---|---|
| 1 | compose ladders (IC, C, A, B1, B2) | setup, exact, random (IC, C) | 41.7 | 30.7 (24.9) | 11.0 (16.8) | 1.36 (1.67) | 2.4 | 1.42 (1.29) | 1.0 (1.1) |
| 2 | subgroup checks | all five | 9.0 | 1.63 (1.16) | 7.4 (7.8) | 5.5 | 7.4 | 1.34 (1.00) | 6.1 (6.4) |
| 3 | stage fsync | setup, contribute, beacon | 7.1 | 7.1 (0.54) | 0 (6.5) | 1.0 (13) | 2.05 | 2.05 (0.35) | 0 (1.7) |
| 4 | key scale, constant time | contribute | 4.32 | 3.24 | 1.07 | 1.33 | 3.52 | 2.67 | 0.86 |
| 5 | random check's MSMs | random | 1.9 | 1.07 (0.97) | 0.8 (0.9) | 1.8 | 1.4 | 0.76 (0.74) | 0.65 |
| 6 | H check without its subgroup checks | exact, random | 1.40 | 0.55 (0.50) | 0.85 (0.90) | 2.5 | 1.39 | 0.55 (0.50) | 0.85 |
| 7 | H hash | setup, exact, random | 0.57 | 0.05 | 0.52 | 11 | 0.57 | 0.05 | 0.52 |
| 8 | L check | exact, random | 0.45 | 0.08 | 0.37 | 5.4 | 0.29 | 0.05 | 0.24 |
| 9 | key scale, public | beacon | 2.92 | 2.57 | 0.35 | 1.14 | 2.42 | 2.12 | 0.30 |

Above the segments, one choice of algorithm: `zkey verify` exact on general coefficients
is 8.2 s slower than the random check today (21.7 against 13.5) and 7.7 at floor (a).

p16, headroom (a) in s: s16 compose 1.5 over the three commands, subgroup checks 1.0
(js16) and 1.2 (s16), fsync 0 (b 0.4), key scale constant time 0.16, H check 0.22, the
rest under 0.1 each. The same order as p19.

## Near floor, leave alone

- **The public key scale, 1.14x.** 15.5 ns a lane against 13.9; the kernel is within the
  measured all-thread spread of the IFMA multiply.
- **The constant-time key scale's lanes.** Without its Fermat round it is 1.18x. The round
  is the one item: 0.39 s (js19) and 0.48 (s19) of 0.86 and 1.07, the constant-time
  work's to change.
- **Compose's operation count on general coefficients.** 1.36x at (a); what is over is
  schedule (rounds, table size, scalar additions), not the kernel.
- **The fsync as a device operation**: it runs at the volume's rate. Only its timing is off.
- Decode, LEM encode, H points, the r1cs walks, the IC and full-width MSMs (1.7 to 2.4x).

## Over 3x, one hypothesis each

- **Subgroup checks, every one (5.0 to 6.3x), and with them the Lagrange read (5.4x) and
  `reduce` (3.1x).** `subgroup::check` fills through `field::bls12_381::fill::BucketFill`,
  scalar Fq at 120 to 125 ns an insert against 14.4 on the IFMA fill, which lives in the
  msm crate where the field crate cannot call it. Its folds are scalar XYZZ too.
- **H hash (11x, 0.17 s a command).** `h_difference` is an ark projective subtraction a
  point on scalar Fq, then `to_affine`, in 32 chunks of 16,384 run one after another; a
  batched affine difference is 12.9 ns a point and gives the same affine bytes.
- **H check's differences (20x).** The same per-point projective subtraction and normalise.
- **H check's Fr NTT (11x).** `ark::ntt` on scalar Fr; the IFMA Fr transform of `e0c16588`
  is not what `C::ntt_forward` reaches here.
- **L check (5.4x).** 32-bit scalars on the 129-bit plan: 10 windows reduced for 3 live.
- **js19's A, B1, B2 (9 to 14x, 0.18 s a command).** Unit terms are scalar XYZZ additions
  (G2 498 ns: 71 of B2's 111 ms), then a normalise over 301,640 slots, most of them empty.
- **zkey verify exact on js19 (3.4x whole)** is the rows above: 2.0 s of its 3.9 are
  subgroup checks, 0.7 the H check's other parts.

## What the floors say to do, in order

1. Move `subgroup::check` onto the IFMA fill: 7.4 s (s19) and 6.1 (js19) over the five
   commands. Then drop the two repeats and draw the H coefficients below lambda: 0.47 s
   more.
2. Start writeback as chunks are written: 6.5 s (s19), 1.7 (js19). Measure the volume
   first (assumption 8).
3. Compose's schedule: batches by list length, unit and per-sum additions on the IFMA
   fill, then a base's table shared with wNAF 6. 11 to 17 s on s19, 1 s on js19. Before
   the table work, count equal coefficients within a slot and a base's terms within a task
   on a real general-coefficient circuit (question 1).
4. Pick the check per run by the count of non-unit A and B coefficients: 8.2 s on an s19
   verify, nothing lost on js19.
5. The small scalar kernels: H hash, the H check's differences and NTT, the L check's
   plan, js19's unit additions. 1.3 s (s19) and 1.5 (js19) together.
6. The secret ladder's inversion onto the constant-time safegcd: 0.4 to 0.5 s.

## Intrinsics still missing

- The volume: sustained and first-200-MB write rates with `fio`, and whether
  `sync_file_range` writeback runs at the same rate beside a busy pool.
- The clock during the one-thread IFMA measurement (assumption 1).
- The Fermat inversion with all threads busy.
- Table-row gathers in the ladder at 2 and 8 MiB a task, G1 and G2.
- An IFMA Fr transform of 2^19 on BLS12-381, alone.
- On a real general-coefficient circuit: terms a slot sharing a coefficient, terms a base,
  and how far apart a base's terms land.
