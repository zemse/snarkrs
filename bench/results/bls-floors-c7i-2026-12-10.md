# BLS12-381 CPU proving on a c7i.2xlarge: floors per segment and headroom, 2026-12-10

Phase 2 of the intrinsic workflow for `BlsCpuBackend`: a floor per segment from the
counts and intrinsics in `bls-intrinsics-c7i-2026-12-09.md` (prover `480a8922`), then
the ranking by absolute headroom. Analysis only, nothing was run. Measured numbers are
that file's warm medians, each segment alone over the 8-thread pool.

## Result

| | 151k | 301k |
|---|---|---|
| prove, measured | 854 | 1640 |
| prove, floor | 216 | 420 |
| ratio | 4.0 | 3.9 |
| top 3 headroom items closed halfway | about 600 | about 1100 |

No large segment is near its floor. The whole gap is MSM (1055 of 1220 ms at 301k) and
the NTT (179).

## Assumptions the floors rest on

1. Usable parallelism is 4, not 8. All-thread over 1T is 3.5 to 4.3x on every field and
   point kernel measured, so hyperthreads add under 8% to compute-bound work.
2. The IFMA multiply can reach port throughput. `vpmadd52` on zmm is one uop on p05,
   0.5 cycles reciprocal throughput, latency 4 (uops.info, Emerald Rapids entry, same
   core family; not measured on this box). At 3.2 GHz all-core (AWS's figure for c7i, not
   measured) the 8-limb Montgomery mul is 264 IFMA uops plus about 30 adds and shifts on
   the same two ports: 147 cycles, 46 ns a vector, 5.7 ns a lane on one core, 1.44 ns
   wall over 4 cores. The sqr is about 246 uops: 4.8 ns a lane, 1.2 ns wall. Measured
   today: mul 13.9 to 16.0 a lane (2.4 to 2.8x the roof), sqr 7.5 (1.6x), all-thread mul
   3.2. If the box turns out to have one usable IFMA port, every MSM floor below rises
   about 1.6x and the ranking does not change.
3. IFMA add and sub stay at the measured 1.3 to 1.5 ns a lane (0.35 ns wall). The 35
   spare bits under R = 2^416 would allow lazier adds; not assumed.
4. Every insert is one batched affine addition, 5M + 1S: no side madds and no retried
   work. For the short top window that needs a different schedule (pairwise sums inside
   a bucket, or a batch sized to the buckets in use), not the busy map.
5. One range per window (8 to 10 tasks for 4 cores is enough), and the bucket reduction
   runs in IFMA at 20M + 4S a bucket, the bucket range split into 8 lane chains.
6. The recode stays 129 bits. A 128-bit recode only changes the window count at c = 16
   (8 windows), whose 4 MiB tables leave L2; the L3 gathers cost back what the window
   saves (195 + 40 ms against 213 for H+L). It buys nothing here.
7. Bucket tables stay in L2. At c = 15 (2 MiB a table) that means 4 tasks at a time,
   not 8.
8. Unmeasured and estimated: Fq inversion 6 us (ark's binary one), one per 1024 inserts,
   1.5 ns wall an insert; moving 8 rows into lane layout and back, about 150 cycles a
   group, 1.5 ns wall an insert (G1); GLV split plus scan about 50 thread-ns a scalar.
9. An IFMA BLS Fr NTT is possible on BN254's layout unchanged: r < 2^255, so 4r < 2^257
   fits five 52-bit limbs with values lazy in [0, 2r), as `crates/ntt/src/ifma.rs` needs
   (4r < 2^260).
10. The algorithm class is fixed: one base table, GLV halves, signed-digit buckets,
    batched affine. Precomputed multiples of the fixed bases (fewer windows for more
    RAM) are outside these floors.
11. 151k entry counts are half of 301k's (the trace gives 1.99 to 2.00 and 8.24 M
    inserts over 10 windows for H+L).

Base rows are read in ascending index order inside a task (`Scan` is built in base
order), so they are a stream, not the DRAM-latency gather the 12-09 note calls them.
The bandwidth roof is 128 B an insert at 50 GB/s: 38 ms for all of H+L at 301k, under a
fifth of the compute floor. Every MSM floor below is compute-bound.

## Per-op floor costs, wall ns over 4 cores

| op | arithmetic | floor | measured today |
|---|---|---|---|
| G1 insert | 5M 7.2 + 1S 1.2 + 8 add 2.8 + layout 1.5 + inversion 1.5 | 14 | 47 to 82 (segment / inserts) |
| G2 insert | 17 Fq mul 24.5 + 44 Fq add 15.4 + layout 3 + inversion 1.5 | 44 | 176 to 247 |
| G1 bucket reduction | 20M + 4S 33.6 + 14 add 5 | 39 | 360 (scalar madd 151 + add 209) |
| G2 bucket reduction | 68 Fq mul 98 + 140 Fq add 49 | 147 | 1202 (498 + 704) |
| Fr butterfly (IFMA, 5 limbs) | mul 123 uops, 0.6, + add and sub 0.4 | 1.0 | 4.75 for the scalar mul alone; BN254 IFMA NTT 1.8 all in |

MSM floor = `windows x (entries x insert + 2^(c-1) x reduction) + prescan`, at the c
that minimises it.

## Floors, 301k (ms)

| segment | floor arithmetic | roof | floor | measured | ratio | headroom |
|---|---|---|---|---|---|---|
| msm H+L | c 15: 9 x (1,646,797 x 14 ns + 16,384 x 39 ns) = 213, + prescan 10 | compute | 223 | 947 | 4.2 | 724 |
| msm B2 | c 13: 10 x (184,697 x 44 + 4,096 x 147) = 87, + 1.2 | compute | 89 | 324 | 3.6 | 235 |
| NTT x3 | 31.5 M butterflies x 1.0 ns; 48 MiB sits in L3, passes need 9 to 22 ms | compute | 32 | 211 | 6.6 | 179 |
| msm A | c 13: 10 x (279,055 x 14 + 4,096 x 39) = 40.7, + 1.8 | compute | 43 | 155 | 3.6 | 112 |
| msm B1 | c 13: 10 x (184,697 x 14 + 4,096 x 39) = 27.5, + 1.2 | compute | 29 | 116 | 4.0 | 87 |
| gather | 803 k Fr mul x 0.6 + 288 k L3 reads x 1.5 + 48 MiB written | bandwidth | 2 | 9.5 | 4.8 | 7.5 |
| pointwise | 524 k mul x 0.6 + 64 MiB through L3 | bandwidth | 1 | 3.3 | 3.3 | 2.3 |
| assemble | constant | | 0.4 | 0.4 | 1.0 | 0 |
| MSMs joined | sum of the four, same 4 cores | compute | 384 | 1439 | 3.7 | 1055 |
| prove | 2 + 32 + 1 + 384 + 0.4 | | 420 | 1640 | 3.9 | 1220 |

H alone 144 (measured 636), L alone 85 (279).

## Floors, 151k (ms)

| segment | floor arithmetic | floor | measured | ratio | headroom |
|---|---|---|---|---|---|
| msm H+L | c 15: 9 x (823 k x 14 + 16,384 x 39) = 110, + 5 | 115 | 363 | 3.2 | 248 |
| msm B2 | c 13: 10 x (92.8 k x 44 + 4,096 x 147) = 46.8, + 0.6 | 47 | 251 | 5.3 | 204 |
| msm A | c 13: 10 x (139.5 k x 14 + 4,096 x 39) = 21.1, + 0.9 | 22 | 116 | 5.3 | 94 |
| NTT x3 | 14.9 M butterflies x 1.0 ns | 15 | 102 | 6.8 | 87 |
| msm B1 | c 13: 10 x (92.8 k x 14 + 4,096 x 39) = 14.6, + 0.6 | 15 | 83 | 5.5 | 68 |
| gather | half of 301k | 1 | 5.2 | 5 | 4 |
| pointwise | half of 301k | 0.5 | 1.75 | 3.5 | 1.3 |
| MSMs joined | sum of the four | 199 | 754 | 3.8 | 555 |
| prove | 1 + 15 + 0.5 + 199 + 0.4 | 216 | 854 | 4.0 | 638 |

## Ranking by absolute headroom

301k: H+L 724, B2 235, NTT 179, A 112, B1 87, gather 7.5, pointwise 2.3.
151k: H+L 248, B2 204, A 94, NTT 87, B1 68, gather 4, pointwise 1.3.

H+L is over half of all headroom at 301k and over a third at 151k. B2 is second at both sizes and
nearly as large as H+L at 151k.

Near floor: assemble only. Gather and pointwise are over 3x by ratio but hold 10 ms
between them; leave them.

## Where each gap comes from

The same model with today's measured kernels (IFMA mul 3.2 ns, scalar XYZZ reductions
at 360 / 1202 ns a bucket) and an ideal schedule (no side madds, one range, best c)
splits each gap into schedule and kernel:

| segment | measured | ideal schedule, today's kernels | floor |
|---|---|---|---|
| H+L 301k | 947 | 413 | 223 |
| B2 301k | 324 | 179 | 89 |
| A 301k | 155 | 83 | 43 |
| B1 301k | 116 | 57 | 29 |
| H+L 151k | 363 | 214 | 115 |
| B2 151k | 251 | 98 | 47 |
| A 151k | 116 | 45 | 22 |
| B1 151k | 83 | 31 | 15 |

Schedule alone is worth 1.7 to 2.7x on every MSM, more than the kernel. Whole prove at
301k with schedule fixes only: 9.5 + 211 + 3.3 + 732 = about 960 ms.

Check of the model: with the native build's 4.6 ns mul and the trace's own counts, L
alone comes to 243 ms (5.70 M adds x 30.6 = 174, 199 k side madds x 160 = 32, sums 33,
prescan 4) against 279 measured, and H+L to 736 against 947.

One hypothesis per segment over 3x:

- H+L (4.2x, 3.2x). At 301k the 9-bit top window sends 1.38 M inserts to scalar XYZZ
  madds: 1.38 M x 160 ns = 221 ms. Scalar running sums over 2 ranges add 103 ms (262 k
  madds x 151 + 303 k adds x 209). That is 324 of the 724. The forced c = 13 run
  (685 ms) confirms the first part.
- B2 (3.6x, 5.3x). The scalar G2 bucket reduction is a fixed cost: 76 k madds x 498 +
  91 k adds x 704 = 102 ms at 301k, and about the same at 151k (c = 12, 45 k buckets),
  which is why B2 only falls from 324 to 251 for half the entries. The fill also runs
  its prefix chain in Fq2 (17 Fq mul an insert) where a norm chain in Fq would need 11.
- A and B1 (3.6 to 5.5x). Same fixed cost in G1: 31 ms of reduction and 18 ms of side
  madds in A at 301k; at 151k c = 12 retries 33 to 35% of inserts in every window and
  99% in the top one. Time scales 1.33 to 1.40x for 2x entries, so over half is fixed.
- NTT (6.6x, 6.8x). There is no vector kernel: 31.5 M scalar Fr mul x 4.75 ns = 150 of
  the 211 ms. BN254's IFMA transform does the same op count in 52 ms on this box, and
  assumption 9 says its layout carries over.
- Gather, pointwise. Scalar Fr mul at 4.75 ns: 803 k x 4.75 = 3.8 ms, 524 k x 4.75 =
  2.5 ms.
- All MSMs, kernel side. The IFMA mul runs at 2.4 to 2.8x its port roof while the sqr is
  at 1.6x. The accumulator operand of `vpmadd52` is on the critical path (4 cycles, four
  in series per column per row), so one mul's latency is about its port time and a
  second chain cannot overlap; the measured 117 ns against 46 on top of that points at
  spills of the 30 live zmm values.

## Top 3 closed halfway

301k: H+L 362 + B2 118 + NTT 90. The MSM parts shrink by the joined factor 0.933
(1439 / 1545): 447 + 90 = 537 ms off, so prove is about 1100 ms (1.5x today, 2.3x
taceo-native). All five halfway: about 1010 ms.

151k: H+L 124 + B2 102 + A 47 = 273, x 0.932 = 254 ms off: about 600 ms.

Halfway on H+L is conservative: the c = 13 run already takes 262 of the 362 ms with no
code change beyond the plan.

## Intrinsics still missing

- IFMA throughput of independent multiplies (4 to 8 unrelated products, no shared
  chain): settles assumption 2, the one all MSM floors scale with.
- Fq inversion, ns per call.
- IFMA sqr all-thread, and an IFMA Fr (5-limb) mul on the BLS modulus.
- Row gather and scatter into lane layout, per group of eight, with tables in L2 and L3.
- GLV split per scalar.
