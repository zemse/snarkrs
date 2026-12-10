# BLS12-381 ceremony on a c7i.2xlarge: baseline, trace, segments, 2026-12-10 UTC

Phases 0, 1 and 3 of the intrinsic workflow for the ceremony commands on the CPU,
BLS12-381 only. Measurement only; source is `900a74dd` (raw Fq and Fr in x86 assembly).
Box: c7i.2xlarge, Xeon Platinum 8488C, 4 cores x 2 threads, 15 GiB, rustc 1.100.1,
`RUSTFLAGS="-C target-feature=+adx,+bmi2"`, release profile (fat LTO), rayon pool 8, the
box idle apart from the run. Every file sits on the root EBS volume and in the page cache
(15 GiB holds every input and output here), so I/O is page-cache I/O, not disk.

Tools: `crates/ceremony/examples/bls_ceremony_trace.rs` (`counts`: op counts per segment,
`segments`: each segment timed alone), and two scripts, not committed, given in the
last section.

Intrinsics are the 12-09 note's (`bls-intrinsics-c7i-2026-12-09.md`) with the field
numbers of `900a74dd`'s commit message, which replaced them: Fq mul 1T eight chains 27.4
ns, one chain 30.9, all threads 7.05; Fq sqr 26.6; Fq add 2.5, sub 2.6; Fq2 mul 102, sqr
63; Fr mul 13.4; G1 XYZZ madd all threads 76, add 104; G2 madd 262, add 366. New here:
Fq and Fq2 inversion, BLAKE2b throughput, page-cache write (all in Phase 3).

## Inputs

| power | circuit for phase 2 | constraints | domain | ptau (raw / prepared) | zkey |
|---|---|---|---|---|---|
| 16 | js_2x2_d32 | 38,451 (n_vars 38,524) | 2^16 | 37.7 / 113 MB | 26.4 MB |
| 19 | js_16x16_d32 | 301,077 (n_vars 301,640) | 2^19 | 302 / 906 MB | 208 MB |

The box's own circom builds in `~/bench/artifacts/bls12381`. Power 19 is the smallest
that serves the 301k circuit; power 20 fits the RAM (prepare peaks under 1 GiB at 19) but
its prepare alone would be about 20 minutes a run, so it was left out.

## Phase 0. Baseline

`cer.sh POWER CIRCUIT ROUNDS`: one round runs the whole pipeline once, `new`, `contribute`,
`beacon`, `verify` (unprepared), `prepare phase2`, `verify` (prepared), `truncate` (every
power below), `groth16 setup`, `zkey contribute`, `zkey beacon`, `zkey verify r1cs` (exact,
the default) and the same with `--check random`. Round 0 is the warm-up and is dropped.
Each command is timed from outside by `/usr/bin/time` (wall, peak RSS). `contribute`'s
output is random, so `beacon` reads round 0's contribution in every round, and likewise
`zkey beacon`: every later output is then byte-comparable across rounds.

Checks: every deterministic output (`new`, `beacon`, `prepare`, the truncate set, `setup`,
`zkey beacon`) has the same md5 in every round at both powers (6 rounds at 16, 4 at 19);
our own `verify` and `zkey verify` (both checks) pass every round; at power 16 snarkjs
0.7.5 verifies our beacon ptau, our prepared ptau and our final zkey, and its own `new`,
`prepare`, `truncate`, `setup` and `zkey beacon` on our inputs give bytes equal to ours;
its `beacon` differs from ours in 16 dead bytes (below).

Medians, s (n = 5 at power 16, 3 at power 19; spread under 2% everywhere except
`truncate` at 16, 0.16 to 0.63).

| command | p16 snarkrs | p16 peak RSS | p19 snarkrs | p19 peak RSS | 19/16 | p16 snarkjs 0.7.5 | snarkjs / snarkrs |
|---|---|---|---|---|---|---|---|
| new | 0.12 | 9 MiB | 1.62 | 9 MiB | 13.5 | 1.46 | 12.2 |
| contribute | 4.91 | 159 MiB | 37.35 | 411 MiB | 7.6 | 47.33 | 9.6 |
| beacon (2^10 SHA-256) | 4.82 | 159 MiB | 37.40 | 411 MiB | 7.8 | 47.06 | 9.8 |
| verify, unprepared | 0.66 | 141 MiB | 4.56 | 372 MiB | 6.9 | 2.73 | 4.1 |
| prepare phase2 | 60.46 | 248 MiB | 544.55 | 777 MiB | 9.0 | 828.11 | 13.7 |
| verify, prepared | 2.94 | 205 MiB | 17.59 | 1348 MiB | 6.0 | 16.30 | 5.5 |
| truncate (all powers) | 0.23 | 62 MiB | 5.92 | 440 MiB | 26 | 2.74 | 11.9 |
| groth16 setup | 0.65 | 173 MiB | 4.44 | 839 MiB | 6.8 | 17.27 | 26.6 |
| zkey contribute | 1.28 | 65 MiB | 9.85 | 283 MiB | 7.7 | 10.87 | 8.5 |
| zkey beacon | 1.28 | 65 MiB | 9.78 | 284 MiB | 7.6 | 10.65 | 8.3 |
| zkey verify r1cs (exact) | 0.90 | 248 MiB | 5.41 | 1315 MiB | 6.0 | 19.27 | 21.4 |
| zkey verify r1cs (random) | 1.24 | 259 MiB | 7.33 | 1363 MiB | 5.9 | | |
| whole pipeline | 79.5 | | 685.8 | | 8.6 | 1003.8 (no random check) | 12.8 |

`prepare phase2` is 76% of the pipeline at power 16 and 79% at 19. The four key-scaling
commands (`contribute`, `beacon`, `zkey contribute`, `zkey beacon`) are most of the rest:
15.5% at 16, 13.8% at 19. Everything else together is under 9%.

snarkjs 0.7.5 at power 16 (`sj.sh`, one run each, `NODE_OPTIONS=--max-old-space-size=12000`,
on our files): `new`, `prepare phase2`, all 15 `truncate` outputs, `groth16 setup` and
`zkey beacon` are byte for byte ours; snarkjs' `powersoftau verify` passes our beacon
ptau and our prepared ptau, and its `zkey verify` passes our final zkey. Its `beacon` on
our contribution differs from ours in 16 bytes, all inside the stored `partialHash`
(file offsets 37,753,045 to 37,753,060, 214 bytes before the end): the response hash
snarkjs prints is ours and the next challenge stored after it is ours. That is the stale
tail of the BLAKE2b buffer past `pos`, the one case `Transcript::update`'s doc comment
says only phase 1 can settle (noble's zero-copy branch depends on the caller's
`Uint8Array` alignment). It reaches no digest and no verifier; it does mean a snarkrs
beacon is not byte-equal to a snarkjs beacon on the same input, so the byte gate for
beacon here is snarkrs against itself.

## Phase 1. Trace

`bls_ceremony_trace counts POWER R1CS`. The batched ladders (`batch::mul_sums_in`) are
replayed on the scalars each command hands them, so the ladder columns are exact for the
group FFT (its twiddles are fixed) and for setup (the r1cs' own coefficients), and are
exact for one random key in contribute and zkey contribute (a real key is as random,
and per ladder the averages over 2^18 to 2^21 ladders are the same at both powers to
three digits). Columns: `dbl` affine doublings, `add` affine additions (the
first digit into a sum is a copy and not counted), `tdbl` / `tadd` the odd-multiple
tables (eight entries a part), `endo` endomorphism images (GLV on G1, 3 `psi` steps an
entry on G2), `inv` batched inversion rounds, each one field inversion (Fq, or Fq through
the norm on G2) plus `3M` a member on G1 and `5M + 2S` on G2 (`invert_pairs`).

A ladder of a random 255-bit scalar, per point: G1 (GLV, two 128-bit halves, width-5
wNAF) 126.0 dbl, 42.4 add, 1 tdbl, 7.0 tadd, 8.0 endo; G2 (four 64-bit base-z digits) 62.9
dbl, 43.3 add, 1 tdbl, 7.0 tadd, 24.0 endo. A batch is 1024 ladders (`KEY_TASK`,
`BUTTERFLIES_PER_TASK`) and takes about 390 inversion rounds on G1 and 300 on G2.

The `~M Fq-mul` figure the probe prints is a model, stated here so it can be replaced:
on G1 a dbl is `2M + 2S` plus the `3M` inversion share, 7, an add `2M + S + 3M`, 6; on G2
an Fq2 mul counts 3 Fq muls and an Fq2 sqr 2, so a dbl is 10 + 7 and an add 8 + 7; an
endo is 1 (G1) or 4 (G2). Squares count as muls; adds, subs, copies and the inversions
themselves are left out.

### Per command, as written in order (n = 2^power)

| command | segment | work | bytes | parallel structure |
|---|---|---|---|---|
| new | write | the generators repeated: `2n-1 + 2n` G1, `n + 1` G2, no arithmetic | 576n B (302 MB at 19) | one thread |
| new | first challenge | BLAKE2b (blake2 crate) | 576n + 64 B | one thread |
| contribute, beacon | read + decode | 4n-1 G1, n+1 G2, Fq range check only | 576n B | per KeyScale call (174,752 G1 or 87,376 G2 points) |
| | subgroup check | per call, see plans below | | pool, then serial |
| | key scale | 4n-1 G1 and n+1 G2 ladders, scalars `first * tau^i` | | 1024-ladder tasks |
| | encode | LEM copy and compressed (x out of Montgomery, sign of y) | | pool |
| | write | the LEM points | 576n B | serial, behind the call |
| | response hash | Transcript (own BLAKE2b) over the compressed form | 288n B | serial, in line, between calls |
| | read back + next challenge | decode, uncompressed encode (out of Montgomery, BE), Transcript | 576n B read, 576n hashed | conversion on the pool, hash serial; after all five sections |
| verify (unprepared) | first challenge | as `new`, on a thread of its own beside the rest | 576n B | one thread |
| | per 2^16 chunk | decode, uncompressed encode, Transcript, 2 MSMs of 32-bit scalars over `chunk - 1` bases (no subgroup check: every scalar is below lambda) | 576n B | chunks serial, MSM windows on the pool |
| | pairings | `same_ratio` checks: 3 keys and 5 links per contribution, 4 for the sections | | serial, negligible |
| verify (prepared part) | per section, per block 2^0..2^top | 32-bit MSM over the raw prefix, Fr NTT of the 32-bit scalars, subgroup check of the Lagrange block, full-scalar MSM over it | 2 x 2^(top+1) points per section | blocks serial, each MSM on the pool |
| prepare phase2 | copy | sections 1 to 7 verbatim | 576n B | serial |
| | per section: subgroup check | the section's prefix (2n-1 or n points) in chunks of 2^20 | | pool |
| | per section: blocks | 2^0..2^top decoded, group iFFT each, affine out, LEM encode, write | 2 x 2^(top+1) - 1 points written per section | all blocks up to 2^20 side by side (`CONCURRENT_MAX`), each pass a rayon fork-join |
| truncate | copy | sections prefix per power 1..P-1 | ~3 x 302 MB at 19 | serial |
| groth16 setup | constraints | two r1cs walks, coefficient section, beside the Lagrange block read: Fq range check of every coordinate and a subgroup check of 3 G1 blocks and the G2 block of the domain | | walks serial, checks on the pool |
| | IC, C, A, B1, B2 | per slot: +-1 coefficients as XYZZ madds, slots of 256+ terms to an MSM, the rest batched ladders 16 terms a sum, 4096 terms a task | | tasks on the pool |
| | H | odd elements of the 2^(k+1) tauG1 Lagrange block, decode and copy | 96 x domain B | |
| | H hash | `tauG1[i+domain] - tauG1[i]`, normalised, uncompressed, csHash | 96 x domain B | csHash on its own thread throughout |
| zkey contribute, beacon | sections 8 (L) and 9 (H) | decode, subgroup check, key scale by one constant `1/delta`, write; chunks of 2^18, the write of chunk i beside the scale of chunk i+1 | 96 x (L + domain) B | 1024-ladder tasks |
| zkey verify r1cs | setup again | as setup without the H section; sections 3 to 7 compared bytewise (exact) or each replaced by one MSM over the Lagrange bases (random) | | |
| | L check, H check | random full-scalar MSMs over the final key's L and over the ptau differences, plus subgroup checks | | |

### Ladders, exact

| command | group | ladders (sums) | terms | dbl | add | tdbl | tadd | endo | inv rounds | model M Fq-mul |
|---|---|---|---|---|---|---|---|---|---|---|
| contribute p16 | G1 | 262,143 | 262,143 | 33,021,893 | 11,114,212 | 262,142 | 1,833,969 | 2,096,112 | 100,497 | 312.8 |
| contribute p16 | G2 | 65,537 | 65,537 | 4,122,533 | 2,836,871 | 65,536 | 458,491 | 1,572,084 | 19,261 | 126.9 |
| contribute p19 | G1 | 2,097,151 | 2,097,151 | 264,181,832 | 88,927,015 | 2,097,150 | 14,672,137 | 16,769,288 | 803,814 | 2,502.3 |
| contribute p19 | G2 | 524,289 | 524,289 | 32,978,261 | 22,692,830 | 524,288 | 3,667,859 | 12,576,444 | 153,736 | 1,015.3 |
| prepare p16 | G1 (3 sections) | 3,080,198 | 5,046,280 | 355,730,456 | 187,605,712 | 4,653,256 | 32,166,408 | 37,212,688 | 1,707,936 | 3,878.5 |
| prepare p16 | G2 | 917,538 | 917,538 | 57,539,474 | 35,906,224 | 917,538 | 6,036,060 | 20,860,794 | 536,230 | 1,706.3 |
| prepare p19 | G1 (3 sections) | 29,360,134 | 48,234,504 | 3,442,461,088 | 1,838,446,899 | 45,089,004 | 312,365,560 | 360,600,064 | 9,967,041 | 37,678.3 |
| prepare p19 | G2 | 8,912,936 | 8,912,936 | 559,768,999 | 357,196,163 | 8,912,936 | 59,501,892 | 205,244,484 | 2,510,607 | 16,739.0 |
| zkey contribute p16 | G1 | 104,053 | 104,053 | 13,214,731 | 4,266,173 | 104,053 | 728,371 | 832,424 | 17,952 | 124.0 |
| zkey contribute p19 | G1 | 825,893 | 825,893 | 104,888,411 | 33,861,613 | 825,893 | 5,781,251 | 6,607,144 | 142,032 | 984.5 |
| setup p16, C | G1 | 14,805 | 26,847 | 1,862,937 | 1,145,467 | 26,847 | 187,714 | 214,561 | 15,748 | 21.4 |
| setup p19, C | G1 | 116,179 | 210,933 | 14,619,275 | 9,001,105 | 210,933 | 1,474,874 | 1,685,807 | 119,593 | 168.4 |

The group iFFT by section, model M Fq-mul (p16 / p19): tauG1 (blocks to 2^(P+1)) 2,007 /
19,403, of which the top block 1,072 / 10,265; tauG2 1,706 / 16,739 (top 917 / 8,883);
alpha and beta 936 / 9,138 each (top 503 / 4,842). G1 runs the passes in pairs (radix 4,
3 ladder sums a butterfly over 5 terms, B and C sharing their doublings) and G2 radix 2
(its four-digit ladders are half as long). Beside the ladders, the shared-denominator `+-`
pairs (`4M + 2S` in the group's field each, plus the inversion share): G1 3,080,194 /
29,360,130, G2 983,041 / 9,437,185, in 10,384 / 52,560 pair inversion rounds at p16 / p19
(G1 radix-4 tasks take two rounds each). Passes: 153 (tauG1) and 136 (each other section)
at p16, 210 and 190 at p19, over 1,740 / 10,572 (tauG1), 2,576 / 10,832 (tauG2) and 1,164
/ 5,452 (alpha, beta each) ladder calls.

Setup's other sections are no ladders at all on these circuits: p19 IC 114 +-1 terms and
one MSM slot of 48,682 terms; A 143,005 +-1 terms and one MSM slot of 2,561; B1 and B2
(G2) 141,947 +-1 terms each; C 698,043 +-1 terms beside its ladders (p16: IC 16 + 6,220
in one MSM, A 18,279 + 321, B1 and B2 18,145, C 89,155). Every +-1 term is one XYZZ madd.

### Hashing, I/O, plans

| item | p16 | p19 |
|---|---|---|
| BLAKE2b, first challenge (new; verify, beside) | 37.7 MB | 302 MB |
| Transcript, contribute response (compressed) | 18.9 MB | 151 MB |
| Transcript, contribute next challenge and verify (uncompressed) | 37.7 MB | 302 MB |
| csHash (setup, zkey verify) | 24.8 MB | 195 MB |
| ptau read by contribute / verify | 37.7 MB | 302 MB |
| ptau written by contribute | 37.7 MB | 302 MB |
| prepare written (7 sections copied, 4 Lagrange) | 113 MB | 906 MB |
| truncate written | 113 MB | 906 MB |
| zkey contribute written (sections 8, 9 rescaled, rest copied) | 26.4 MB | 208 MB |

Subgroup check plans (`subgroup::shape`, 8 threads), each a batched-affine bucket fill of
64 random bits a point then a fold and 64 to 66 single-point tests: 65,536 points c 8, 8
windows, 2 chunks; 131,071 to 262,144 points c 11, 6 windows, 3 chunks; 524,288 to 2^20
c 13, 5 windows, 4 chunks. Inserts are about `points x windows`.

MSM plans for verify's 32-bit scalars: a 2^16 chunk is c 13, 10 windows, of which 3 hold a
nonzero digit (the plan sizes windows for 129-bit halves whatever the scalars are); the
Lagrange check's raw blocks at 2^19 / 2^20 are c 13 / 15 with 10 / 9 windows, again 3
live. Its full-scalar MSMs over the Lagrange blocks: 2^19 G1 or G2 c 15, 9 windows, 2
ranges; 2^20 G1 the same. zkey verify's L check (p19) 301,605 bases, c 13, 10 windows; H
check 2^19 bases c 15, 9 windows.

## Phase 3. Segments

`bls_ceremony_trace segments POWER DIR R1CS REPS` on the files round 3 left: each
segment alone over the 8-thread pool, a median of 5 (power 16) or 3 (power 19) after a
warm-up; at power 19 the group FFT blocks are one cold run each (they run for minutes).

New intrinsics from the same probe: Fq inversion 9.72 us, Fq2 9.78 us (one thread, a
dependent chain; Fq2 goes through the norm, so it is one Fq inversion plus a few muls).
BLAKE2b: the blake2 crate 1.06 GB/s (first challenge, 37.7 MB in 35.5 ms; 302 MB in 275.5
ms is 1.10 GB/s), the crate's own `Transcript` 0.85 GB/s (37.7 MB in 44.6 ms, 302 MB in
351 ms), both one thread. `std::fs::write` of a fresh 12.6 to 100 MB file to the page
cache: 25.5 ms for 12.6 MB (494 MB/s) at p16, 557 ms for 101 MB (181 MB/s) to 141 ms for
50 MB (357 MB/s) at p19, dirty-page throttling included; an upper bound for the CLI's
writes, which overlap the next chunk's compute in `zkey contribute` and not elsewhere.

### contribute (and beacon), ms

| segment | p16 | p19 | 19/16 | share of CLI at 19 |
|---|---|---|---|---|
| decode (all sections) | 1.9 | 26.4 | 13.9 | 0.1% |
| subgroup check | 251.9 | 1,919.4 | 7.6 | 5.1% |
| key scale | 4,357.4 | 34,922.8 | 8.0 | 93.5% |
| encode LEM + compressed | 4.9 | 37.6 | 7.7 | 0.1% |
| response hash (serial) | 22.2 | 175.1 | 7.9 | 0.5% |
| read back, decode, uncompressed encode | 6.5 | 49.9 | 7.7 | 0.1% |
| next-challenge hash (serial) | 44.6 | 351.2 | 7.9 | 0.9% |
| write | 77.8 | 1,556.9 | 20.0 | (upper bound) |
| sum | 4,767 | 39,039 | | |
| CLI median | 4,910 | 37,350 | | |

Key scale by section, wall us a ladder (p16 / p19): G1 tauG1 11.48 / 11.29, alpha 11.43 /
11.57, beta 11.47 / 11.58; G2 tauG2 20.63 / 20.89. Flat in n, as it should be: linear
work, no fixed cost. Thread-time a G1 ladder is 92 us over 8 threads; the model's
1,193 Fq-mul a G1 ladder at the all-thread 7.05 ns gives 8.4 us wall against 11.5
measured (1.36x), and 1,937 a G2 ladder gives 13.7 against 20.9 (1.53x; the model's Fq2
weights are low, Fq2 mul measured 3.7 Fq muls). Additivity: the segments sum to 97% (p16)
and 104% (p19, with the write's upper bound) of the CLI.

### verify, unprepared, ms

| segment | p16 | p19 | 19/16 |
|---|---|---|---|
| decode | 1.8 | 14.9 | 8.3 |
| uncompressed encode (and the probe's copy of each chunk) | 9.1 | 156.3 | 17 |
| next-challenge hash (serial) | 44.0 | 351.3 | 8.0 |
| 32-bit MSMs, 2 a 2^16 chunk | 486.1 | 3,967.5 | 8.2 |
| sum | 541 | 4,490 | |
| first challenge hash (beside, one thread) | 35.5 | 275.5 | |
| CLI median | 660 | 4,560 | |

Per 2^16-chunk MSM of 32-bit scalars: G1 30.0 ms (p16) and 32.6 (p19), G2 119 and 117:
flat per chunk, linear in chunks. For scale, 12-09 measured a dense G1 2^16 MSM at 106
ms (IFMA fill); these run 3 live windows of 10.

### verify, prepared part (`verify_lagrange`), ms, blocks 2^0..2^top summed

| section | decode | raw 32-bit MSMs | Fr NTT | subgroup check | Lagrange full MSMs | sum |
|---|---|---|---|---|---|---|
| 12 tauG1, p16 | 2.8 | 102.0 | 30.3 | 175.4 | 280.0 | 590.5 |
| 13 tauG2, p16 | 2.5 | 140.0 | 16.6 | 258.2 | 457.3 | 874.6 |
| 14 alpha, p16 | 1.5 | 57.8 | 16.6 | 112.8 | 164.1 | 352.8 |
| 15 beta, p16 | 1.5 | 58.5 | 16.6 | 112.0 | 166.3 | 355.1 |
| 12 tauG1, p19 | 42.1 | 728.2 | 236.4 | 884.7 | 1,650.8 | 3,542.3 |
| 13 tauG2, p19 | 17.7 | 1,214.0 | 116.9 | 1,488.5 | 2,640.1 | 5,477.2 |
| 14 alpha, p19 | 10.2 | 379.6 | 114.6 | 508.5 | 907.1 | 1,920.0 |
| 15 beta, p19 | 10.0 | 377.3 | 115.4 | 516.0 | 905.8 | 1,924.5 |

Sum 2,173 ms (p16) and 12,864 (p19) against the CLI's prepared-minus-unprepared verify,
2,280 and 13,030: additive within 5% and 1%. 19/16 = 5.9: sublinear, because the MSMs
pick wider windows as the blocks grow.

### prepare phase2, ms

Each section's subgroup check, its blocks transformed alone (all of them at p16, the top
two at p19, one cold run each there), and all of its blocks side by side as the CLI runs
them. Section 5 (beta) is section 4's work again and was left out at p19.

| section | subgroup check | top block alone | next block alone | all blocks side by side | model at 7.05 ns | measured / model |
|---|---|---|---|---|---|---|
| 12 tauG1, p16 (to 2^17) | 72.8 | 10,762 | 5,075 | 20,491 (alone, summed: 20,754) | 14,150 | 1.45 |
| 13 tauG2, p16 (to 2^16) | 104.1 | 9,775 | 4,608 | 19,163 (18,911) | 12,030 | 1.59 |
| 14 alpha, p16 | 40.1 | 5,033 | 2,396 | 9,844 (9,977) | 6,600 | 1.49 |
| 15 beta, p16 | 41.5 | 4,950 | 2,378 | 9,550 (9,817) | 6,600 | 1.45 |
| 12 tauG1, p19 (to 2^20) | 376.4 | 100,888 | 47,820 | 184,593 | 136,790 | 1.35 |
| 13 tauG2, p19 (to 2^19) | 612.5 | 90,392 | 42,681 | 170,329 | 118,010 | 1.44 |
| 14 alpha, p19 | 222.0 | 48,715 | 23,006 | 92,564 | 64,420 | 1.44 |

The "model" is the section's ladder Fq-mul count above times the all-thread Fq mul, the
`+-` pairs, adds and inversions left out. Additivity: subgroup checks plus side-by-side
sections sum to 59,307 ms at p16 against the CLI's 60,460 (98%), and with beta taken as
alpha to 541,483 at p19 against 544,550 (99.4%); the copy of sections 1 to 7, the decode
and the LEM encode (top block 1.6 to 3.9 ms) are noise. A block costs `p 2^p`: 2^20 over
2^19 is 2.11 (tauG1) and 2^19 over 2^18 2.12 (tauG2), against 2.11 predicted; no fixed
cost anywhere. The top block is 52 to 55% of its section and the next 25%, so the small
blocks are a fifth.

Inversions: 12.53 M rounds at p19 (G1 9.97 M, G2 2.51 M, pairs 0.05 M) at 9.72 us is
122 thread-s, about 15 s of wall over 8 threads (30 if only the 4 cores count): 3 to 6% of
prepare, inside the measured-over-model gap.

### zkey contribute (and zkey beacon), ms

| segment | p16 | p19 |
|---|---|---|
| decode | 0.5 | 4.1 |
| subgroup check (per 2^18 chunk) | 65.0 | 393.1 |
| key scale, one constant scalar | 1,124.0 | 9,329.0 |
| sum | 1,190 | 9,726 |
| CLI median | 1,280 | 9,850 |

11.3 us wall a ladder at p19, the same as contribute's G1; the model (984.5 M Fq-mul at
7.05 ns, 6,941 ms) puts it at 1.34x.

### setup and zkey verify, s, from their own `-v` stages (0.1 s resolution)

| stage | setup p16 | setup p19 | zkey verify exact p19 | zkey verify random p19 |
|---|---|---|---|---|
| constraints (r1cs walks beside the Lagrange read) | 0.2 | 1.3 | 1.3 | 1.3 |
| IC | 0.0 | 0.1 | 0.1 | 0.1 |
| H (copy) | 0.0 | 0.0 | | |
| H hash | 0.0 | 0.2 | 0.2 | 0.2 |
| C | 0.3 | 1.9 | 2.1 | 2.1 |
| A, B1, B2 | 0.0 x 3 | 0.1 x 3 | 0.1 x 3 | 2.0 to 2.2 combined |
| csHash | 0.0 | 0.1 | 0.1 | 0.1 |
| H check | | | 1.3 to 1.4 | 1.3 to 1.4 |
| CLI median | 0.65 | 4.44 | 5.41 | 7.33 |

The r1cs walks themselves take 1.8 ms (p16) and 15.3 ms (p19) alone, so the
`constraints` stage is the Lagrange read: the Fq range check and the subgroup check of
3 x 2^19 G1 and 2^19 G2 points, which from the Lagrange check's numbers is about 3 x 250 +
745 ms, a little over the stage's 1.3 s. C's model is 168.4 M Fq-mul of ladders (1.19 s) plus 698,043 XYZZ madds at 76 ns
(0.05 s) against 1.9 to 2.1 measured. The random check is slower than the exact one: its
three MSMs over the Lagrange bases (2.1 s) cost more than composing A, B1 and B2, which on
these circuits are all +-1 terms.

## Ranking by absolute time

One pipeline run at p19, segments by absolute time, with where they sit against the
simplest model (ladder field muls at the all-thread raw Fq mul, 7.05 ns), and a
hypothesis each. The floors themselves are for the next phase.

| # | segment | where | p19 s | share | measured / model | hypothesis |
|---|---|---|---|---|---|---|
| 1 | group iFFT ladders and `+-` pairs | prepare | 540.1 | 78.8% | 1.35 to 1.44 | see below |
| 2 | key scale ladders, random scalars | contribute, beacon | 69.8 | 10.2% | 1.36 (G1), 1.53 (G2) | same kernel as 1 |
| 3 | key scale ladders, one scalar | zkey contribute, zkey beacon | 18.7 | 2.7% | 1.34 | same kernel |
| 4 | Lagrange check (full MSMs 6.1, subgroup checks 3.4, raw 32-bit MSMs 2.7, NTT 0.6) | verify prepared | 12.9 | 1.9% | | MSM plan, below |
| 5 | 32-bit MSMs, 2 a 2^16 chunk | verify (twice in the pipeline) | 7.9 | 1.2% | | MSM plan, below |
| 6 | C section, constraints stage, H check, combined MSMs | setup, zkey verify x2 | 14.9 | 2.2% | C 1.5 to 1.7 | Lagrange subgroup check rerun per command |
| 7 | truncate | | 5.9 | 0.9% | | page-cache writes, 153 MB/s |
| 8 | subgroup checks | contribute, beacon, zkey x2 | 4.6 | 0.7% | | |
| 9 | serial BLAKE2b (response + next challenge; verify's) | contribute, beacon, verify x2 | 1.8 | 0.3% | | one thread at 0.85 GB/s |
| 10 | new | | 1.6 | 0.2% | | 302 MB written + 0.28 s hash |

Ladders are 92% of the pipeline (rows 1 to 3 plus setup's C), everything else 8%.

1. **The batched affine ladder runs on scalar raw Fq.** Every row 1 to 3 is the same
   `batch::mul_sums_in` kernel and sits 1.34 to 1.6x over the scalar-mul model, the gap
   being adds and subs (not modelled), the per-round inversion (3 to 6%, 9.72 us each),
   and G2's Fq2 weights (an Fq2 mul is 3.7 Fq muls measured, 3 in the model). The model
   itself is the larger target: the 12-09 note measured the 8-lane IFMA Fq mul at 3.2 to
   4.6 ns a lane all-thread (generic and native builds) against 7.05 for raw asm now, and the ladder is already the ideal SIMD shape (a
   task is 1024 independent ladders in lockstep, every round one operation across all of
   them). That is the one lever on 92% of the time. Untested.
2. **The group FFT's algorithm.** `n/2 log n` products per block, each a full 255-bit
   twiddle (128 GLV steps on G1, 64 on G2), radix 4 on G1 to share doublings between B
   and C. Whether a different split (radix, four-step with fewer full twiddles, or a
   transform shape that makes the products cheaper) beats `n log n` ladders is a floor
   question for the next phase; the counts above are what any such floor starts from.
3. **Side-by-side blocks buy nothing and cost RAM** (above): a RAM change, not a speed one.
4. **MSMs planned for 129-bit halves whatever the scalars are.** `verify`'s 32-bit scalars
   (and the Lagrange check's raw side) get c 13 to 15 and 9 to 10 windows of which 3 hold
   a digit; every dead window still walks every entry and reduces 4,096 to 16,384 buckets,
   and `Bases::new` builds the endomorphism image of every base though every second half
   is zero. A 32-bit G1 2^16 MSM takes 30 to 33 ms, against 106 the 12-09 note measured
   for a dense 255-bit one (on older field code): about 3.3x less for an 8x narrower
   scalar. Rows 4 and 5 hold 10.6 s of 32-bit MSMs at p19 (2.7 + 7.9).
5. **Subgroup checks of the same Lagrange blocks in every command.** setup, zkey verify
   exact and zkey verify random each check 3 x 2^19 G1 and 2^19 G2 (about 1.3 s each at
   p19), and verify's Lagrange check checks them again (3.4 s). Needed for soundness on
   untrusted input; only the repetition is cost.

Nothing is flat in n. Per unit every segment is constant across the two sizes (a ladder
11.3 to 11.6 us on G1 and 20.6 to 20.9 on G2, a 2^16 32-bit MSM 30 to 33 ms G1 and 117 to
119 G2, a group FFT block `p 2^p`), and command totals scale 6 to 9x for 8x the points.
The exceptions are I/O: `truncate` 26x and `new` 13.5x, the page cache throttling dirty
writes as the files grow past what it absorbs at once, and `verify` prepared at 6.0x,
sublinear because its MSMs widen their windows.

## RAM and the trade-offs already in the code

Peak RSS is in the baseline table. It counts the pages of the mapped input files a
command touched, so a command that maps its ptau shows that much on top of its heap
(contribute at p19: 411 MiB with a 302 MB input mapped). Largest at p19: `verify`
prepared 1,348 MiB, `zkey verify` 1,315 (exact) and 1,363 (random), `setup` 839,
`prepare` 777. Nothing came near the 15 GiB here, so every command took its in-RAM path
(`G16_CEREMONY_MEM` unset, `auto`: free less a tenth of RAM, at most three quarters).

What the code already trades, as read in the source:

- `prepare`: the in-RAM gate per block (`bls::prepare_section`, `in_ram_bytes`), and past
  it the four-step out-of-core transform through a scratch file (`spill.rs`): `n` more
  twiddle products than the in-RAM path and the block twice each way on disk. Not taken
  here.
- `prepare`: all of a section's blocks up to 2^20 are transformed side by side
  (`CONCURRENT_MAX`, `in_ram_blocks`), so about twice the top block is resident. Measured
  at p16 it buys nothing: tauG1 20,491 ms side by side against 20,754 for the blocks one
  after another (1.3%), tauG2 19,163 against 18,911 (1.3% slower), alpha 9,844 against
  9,977, beta 9,550 against 9,817. Each block's passes already fill the pool. At p19 tauG1's
  2^20 and 2^19 blocks alone are 148.7 s of the section's 184.6 side by side, in line
  with `p 2^p` for the rest. RAM is being spent for no speed; going one block at a time
  would lower the peak at no measured cost (a RAM saving, not a speed proposal).
- `contribute`: streams 16 response chunks a `KeyScale` call (`KEY_GROUP`), so its heap
  does not grow with the power; the input is mapped.
- `zkey contribute`: chunks of 2^18 with the write of one chunk beside the scale of the
  next (`CHUNK_POINTS`).
- `verify`: 2^16-point chunks for the powers, 2^20 for the Lagrange MSMs
  (`LAGRANGE_CHUNK`); every block's scalars are held for the NTT.
- `zkey verify`: the H check's chunk is 2^21 points, or 2^19 under a RAM limit
  (`CHECK_CHUNK_LOW`, about 14% more MSM work there); the setup it reruns spills its
  term lists under a limit (`SpilledTerms`).
- `setup`: csHash on a thread of its own with a two-message queue (`HASH_QUEUE`), so the
  serial BLAKE2b overlaps the composition.

Nothing proposed in this note trades RAM for speed.

## Scripts

Both ran on the box from `~`; `B` is `~/x/target/release/snarkrs` built from `900a74dd`
with the flags above.

`cer.sh POWER CIRCUIT_DIR ROUNDS`, in `~/cer/pPOWER`, each command under
`/usr/bin/time -f "%e %M"`, its md5 appended after each deterministic output:

```sh
HASH=0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20
for r in $(seq 0 $ROUNDS); do
  $B powersoftau new bls12381 $P pot_0000.ptau
  $B powersoftau contribute pot_0000.ptau pot_c.ptau --name=c1 -e=bench$r   # round 0 keeps it as pot_0001
  $B powersoftau beacon pot_0001.ptau pot_b.ptau $HASH 10 --name=b
  $B powersoftau verify pot_b.ptau
  $B -v powersoftau prepare phase2 pot_b.ptau pot_final.ptau
  $B powersoftau verify pot_final.ptau
  $B powersoftau truncate tr/pot_final.ptau                                 # a copy in tr/
  $B -v groth16 setup $CIR/circuit.r1cs pot_final.ptau c0.zkey
  $B zkey contribute c0.zkey c1r.zkey --name=z1 -e=bench$r                  # round 0 keeps it as c1
  $B zkey beacon c1.zkey cb.zkey $HASH 10 --name=zb
  $B -v zkey verify r1cs $CIR/circuit.r1cs pot_final.ptau cb.zkey
  $B -v zkey verify r1cs $CIR/circuit.r1cs pot_final.ptau cb.zkey --check=random
done
```

`sj.sh`, power 16, in `~/cer/p16`, after `cer.sh 16`: `snarkjs powersoftau new bls12381
16`, `contribute pot_0000.ptau`, `beacon pot_0001.ptau ... $HASH 10 -n=b`, `verify
pot_b.ptau`, `prepare phase2 pot_b.ptau`, `verify pot_final.ptau`, `truncate` of a copy of
`pot_final.ptau` (and `snarkrs powersoftau truncate` of another copy, compared file by
file), `groth16 setup` on `pot_final.ptau`, `zkey contribute c0.zkey`, `zkey beacon
c1.zkey ... $HASH 10 -n=zb`, `zkey verify` of `cb.zkey`; each output `cmp`ed with ours.

Probe: `bls_ceremony_trace counts 16|19 R1CS` (0.3 s and 3.3 s), `bls_ceremony_trace
segments 16 ~/cer/p16 R1CS 5` and `segments 19 ~/cer/p19 R1CS 3`.
