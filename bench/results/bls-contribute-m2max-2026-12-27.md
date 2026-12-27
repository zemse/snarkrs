# `powersoftau contribute` on BLS12-381 with Metal, aimed at power 28: trace, segments, the device's roof, floors and a ranking, 2026-12-27

Phases 1 to 3 of the intrinsic workflow for one command, `snarkrs powersoftau contribute
--backend metal` on BLS12-381, the standard route of the power 28 ceremony (2^30 - 1 G1
and 2^28 + 1 G2 points, 154.6 GB in and out). Measurement and analysis only: the hot path
is unchanged. Source is main at `5422de00` plus the probes of `c48d1564`
(`bls_secret_roof`, `bls_secret_steps calls` and `none`, `bls_ceremony_trace sides`, and a
command buffer's window on the driver's clock in the `G16_METAL_CB_TIMES` line). The CPU
is here only as what it does in a Metal run: its share of the ladders, the device's host
work, the checks, encodings, hashes and IO.

Machine: MacBook Pro, Apple M2 Max (Mac14,6), 8 performance and 4 efficiency cores, 96
GiB, 38-core GPU, macOS 27.3, on mains. Powers 17, 19, 21 and one run at 24; inputs are
files with one contribution on them (`bls12381_local_21.ptau` at 21).

**The Mac was never quiet.** Other sessions (compilers, test suites, two virtual machines)
held the one-minute load average between 9 and 17 for about ten minutes and between 35
and 160 for the rest. So this note leans on what load does not move: counts, and the
device's own clock (`GPUEndTime - GPUStartTime` of each command buffer, and where its
window sits among the others). Wall times carry their load and are upper bounds on a
quiet machine; the two findings that are wall-clock only (the pool's rate beside the
device, the tail) say so.

Checks: every timed contribution was read back by `snarkrs powersoftau verify` (exit 0:
16 of 16 in process, the runs under `G16_BLS_CER_SECRET_THREADS` and `RAYON_NUM_THREADS`
and the CPU's one included, and 4 of 4 of the CLI's), and a power 19 file of the Metal
backend by snarkjs 0.8.1 (`Powers of Tau Ok!`; the run with 12,288 threads a buffer and
G2 in three dispatches, so the furthest from the shipped constants). The other lane's
power 24 Metal file, shipped constants, passed snarkjs 0.8.1 the same morning.
`challenge contribute`'s responses were imported and the result verified (4 of 4). `bls_secret_steps
none` writes a file that is no contribution; its time is a probe's, marked as such.
`bls_secret_roof` times kernels and reads no output: its ladder kernel is the shipped
`bsec_mul`, whose bytes the real runs check.

## Result

1. **The device runs one 8,192-thread command buffer at a time and is busy 87 to 94% of
   the key scale.** Buffers never overlap (the sum of their GPU times equals the union of
   their windows, to the millisecond, in every run). A G1 product costs the device 2.24
   to 2.30 us and a G2 one 6.0 to 6.1, at every power: 18.3 ms a G1 buffer, 24.5 a G2
   buffer and two of those a product. The survey's "1.75 us" was the two sides' sum read
   as the device's.
2. **8,192 threads do not fill this GPU.** The same kernel in one dispatch of 12,288
   threads is 1.92 us a G1 product and 4.58 a G2 one, and from 49,152 threads up 1.74 to
   1.80 and 4.05 to 4.27. In real contributions `G16_BLS_CER_SECRET_THREADS=12288` gave
   1.94 to 1.96 and 4.90 to 5.08 us on the device's clock, files verified. Wider than
   that a buffer is too long to be left alone by macOS (113 ms for 65,536 G1 ladders), so
   the rest of it needs the ladder cut by digits with the table kept on the device.
3. **A tenth of the device's time is the gap between two key scale calls.** A call is 16
   response chunks (174,752 G1 or 87,376 G2 points, 0.35 to 0.45 s). At its end the
   device waits out the last readback and the CPU's last batches, then the next call's
   scalar powers on one thread (8 ms), its first pack and a first buffer that runs 27 ms
   where the rest run 18. 22 gaps over 1 ms in 19 calls at power 19, 88 in 73 at power
   21, 667 in 577 at power 24: 8.0, 10.3 and 12.9% of the span.
4. **Beside the device the pool does a G1 ladder in 7.5 to 11 us of wall and a G2 one in
   12 to 21** (load 9 to 17), where the survey's CPU engine alone did them in 4.65 and
   8.9, so it carries 18 to 26% of the G1 points and 25 to 37% of the G2 ones where the
   two rates say 33 and 40%. Most of that is the machine and not the command: at one load
   (59 to 66) the CPU-only contribution took 164 thread-us a G1 product and the pool
   beside the device 194, a factor of 1.2 (see "The pool beside the device").
5. **The kernel is 2.0x its field operations' roof, and three things make it up.** A G1
   product is 1,958 Fq products and 3,689 additions, 1.11 us at the device's sustained
   2,048 M products/s and 24.2 G additions/s. The complete doubling and addition run at
   88 and 81% of their own operations in a chain (register pressure: an addition holds
   more than the 128 registers a thread has; 1.18x in all), the kernel is 1.32x its
   chains (the masked scan is over half of that: 0.23 to 0.26 us, 12 to 13% of a
   product), and a buffer of 8,192 threads is 1.27x a wide one.
6. **Nothing is flat in n and nothing waits on the disk.** The key scale is 4.1 to 4.4x
   for 4x the points, the tail (the next challenge's hash over the file read back) 3.5 to
   6.3x under its load. The side thread's work (read, subgroup check, encode, response hash, write) is
   0.10 to 0.15 s a job against a call of 0.35 to 0.45 s and hides behind it; the gaps
   between calls sum to 0 to 10 ms on a machine at load 9 to 17. Under load 75 and more
   they reach 0.2 to 2 s at power 19: the device then waits for the CPU.
7. **No drift in 244 s at power 24**: the G1 buffer's median is 18.27 ms in the first
   eighth of the run and 18.15 in the last, on a laptop other work had kept hot for
   hours; `pmset -g therm` recorded no warning. A 40-minute run was not made.
8. **Power 28 today is 58 to 63 minutes at loads of 11 to 16** (16 x the 216.9 s of
   power 24 at load 16; 3,520 s of key scale by power 19's rates at load 11 to 15 plus
   200 to 240 s of tail) and about 52 on a quiet Mac if the pool reaches the survey's
   rate; 39 at floor (a) and 32 at floor (b). The serial hash pass is 160 to 240 s of
   it whatever else changes.
9. **`challenge contribute` on Metal keeps the device 22 to 56% busy** (8.1 s of GPU
   time in a command of 14.4 to 36 s): 14.4 to 15.5 s against 7.8 to 8.6 for `contribute`
   at power 19 back to back, 124.0 against 32.8 at power 21. Its loop is serial and a call is one megabyte of points (10,922 G1): one
   buffer a call, then the device idles through the read, decode, check, encode, write
   and hash. Ranked on its own below.

## Phase 1. Trace

`n = 2^P`. Counts only; `bls_secret_roof counts` prints the device's from the source the
library compiles.

```
segment 0   open, key, header              mmap of the input; 3 Fr and 3 G1 from the seed
segment 1   read ahead (side threads)      a job's bytes out of the map, decoded: 96 B a G1 point, 192 a G2
segment 2   subgroup check (side threads)  one batched check a job, 64-bit soundness, 4 threads
segment 3   key scale, a call a job        4n - 1 G1 and n + 1 G2 ladders, device and pool at once
segment 4   write behind (side threads)    encode LEM and compressed, 4 threads; write; response hash, serial
segment 5   next challenge                 the new file read back, converted (pool), hashed (serial)
segment 6   record, sync, rename           one record; fsync; rename
```

Sizes. A job is 16 response chunks: 16 x 10,922 = 174,752 G1 points or 16 x 5,461 =
87,376 G2 points, 16.8 MB either way (`KEY_GROUP`, `response_chunk`). Sections in file
order: tauG1 2n - 1, tauG2 n, alphaTauG1 n, betaTauG1 n, betaG2 1.

| | power 17 | 19 | 21 | 24 | 28 |
|---|---|---|---|---|---|
| G1 ladders | 524,287 | 2,097,151 | 8,388,607 | 67,108,863 | 1,073,741,823 |
| G2 ladders | 131,073 | 524,289 | 2,097,153 | 16,777,217 | 268,435,457 |
| key scale calls, G1 + G2 | 4 + 3 | 12 + 7 | 48 + 25 | 384 + 193 | 6,147 + 3,074 |
| bytes read, and written | 75.5 MB | 302 MB | 1.21 GB | 9.66 GB | 154.6 GB |
| response hash, bytes (serial, in line) | 37.7 MB | 151 MB | 604 MB | 4.83 GB | 77.3 GB |
| next challenge hash, bytes (serial, second pass) | 75.5 MB | 302 MB | 1.21 GB | 9.66 GB | 154.6 GB |
| device buffers, measured (8,192 threads each) | 68 to 76 | 312 to 337 | 1,301 to 1,344 | 10,495 | about 168,000 |

A product on the device (`bsec_mul`, a thread a product, counted in the emitted source):

| | G1 | G2 |
|---|---|---|
| split | 2 parts of 128 bits (lambda) | 4 parts of 64 bits (psi) |
| digits a part, radix 16, odd, signed | 33 | 17 |
| table | 8 complete additions (P, 3P .. 15P), projective | the same |
| doublings | 128 | 64 |
| additions, table included | 75 | 79 |
| masked scans of 8 entries | 68, 19,584 words read | 72, 41,472 words |
| endomorphism products | 34 | 252 |
| a complete addition | 12 Fq products, 27 additions or subtractions | 36, 118 |
| a complete doubling | 8, 13 | 22, 64 |
| **Fq products, additions** | **1,958, 3,689** | **4,504, 13,418** |
| dispatches a product | 1 | 2, the table built in each: 4,792 products |
| bytes up, down | 96 + 32, 144 | 192 + 32, 288 |

A buffer is one dispatch of 8,192 threads in threadgroups of 64. A piece is up to 4
buffers (G2: 2 for each half of the ladder) that one of two host threads packs, submits
and waits on; its readback (unpack, one shared constant-time inversion a 1,024 points,
on-curve, three points against the CPU's ladder) is the host pool's, 4 threads. The sync
points are a piece's wait and the call's end.

A product on the pool (`batch::secret`, batches of 64 to 256 beside the device): the same
split and digits in affine coordinates with one shared constant-time inversion a round.
G1: a table of 1 doubling and 7 additions (variable-time inversion, public), 128
doublings, 67 additions, 66 scans, 203 rounds a batch. G2: 64, 71 and 68, 143 rounds.

What is serial: the job loop (a call starts when the one before has returned and its
points are checked), a call's scalar powers (one thread, 174,752 raw Fr products), the
response hash (one thread, behind each job), the next challenge's hash (one thread, after
everything, since it starts with the response hash), and the device's queue, which runs
one buffer at a time.

Threads alive in a call: 12 of the pool in the ladders, 4 of the device's host pool (2
of them waiting on buffers), 4 side threads: 20 on 12 cores.

## Phase 3. Segments

`bls_secret_steps contribute IN OUT metal calls` under `G16_BLS_METAL_PROFILE=1
G16_METAL_CB_TIMES=1`, one command a turn of the lock shared with the other lane, then
`snarkrs powersoftau verify`. In process, pinned entropy, the CLI's own path below the
argument parser.

### The quietest runs, ms

| segment | power 17 (load 9 to 10) | 19 (load 11 to 15) | 4x | 21 (load 57 to 75) | 4x | 24 (load 54 to 122) |
|---|---|---|---|---|---|---|
| head, to the first call | 51 | 58 | | 72 to 128 | | 207 |
| key scale, G1 | 1,012 | 4,178 | 4.13 | 18,316 to 18,997 | 4.4 | 153,445 |
| key scale, G2 | 584 | 2,698 | 4.62 | 11,009 to 11,590 | 4.1 | 85,283 |
| between calls (the side thread not done) | 0 | 1 | | 10 to 468 | | 5,690 |
| tail: last write, next challenge, record, sync | 114 | 539 | 4.7 | 1,869 to 3,391 | 3.5 to 6.3 | 38,478 |
| **whole** | **1,762** | **7,475** | 4.24 | **32,853 to 32,995** | 4.4 | **283,108** |
| us a G1 point, both sides | 1.93 | 1.99 | | 2.18 to 2.27 | | 2.29 |
| us a G2 point | 4.46 | 5.15 | | 5.25 to 5.53 | | 5.08 |
| of the points, the pool's, permille, G1 and G2 | 257, 375 | 176, 246 | | 125 to 140, 163 to 210 | | 126, 217 |

All runs: power 17 1.762, 1.970, 2.010 s (median 1.970, min 1.762, load 9 to 11); power
19 7.475 (load 11 to 15), 9.482, 9.773 (load 75 to 85); power 21 32.853, 32.995 (load 57
to 75); power 24 283.1 (load 54 to 122; the other lane's CLI run of the same input took
216.9 s at load 16, 204 s of it the key scale and 12.6 the tail). The CLI at power 19:
7.84, 8.36, 8.63 s (load 33 to 48), power 21 32.75.

### The device, by its own clock

| | power 17 | 19 | 21 | 24 |
|---|---|---|---|---|
| buffers | 68 | 312 | 1,301 | 10,495 |
| GPU ms: sum, and the union of the windows | 1,385, 1,385 | 6,291, 6,291 | 26,284, 26,284 | 212,891, 212,890 |
| span, first start to last end | 1,576 | 6,839 | 29,299 | 244,341 |
| busy | 87.9% | 92.0% | 89.7% | 87.1% |
| gaps over 1 ms: count, sum, longest | 6, 191, 83.5 | 22, 548, 73.0 | 88, 3,014, 176.8 | 667, 31,439, 320.0 |
| a G1 buffer, ms; us a product | 18.6; 2.295 | 18.2; 2.255 | 18.3; 2.253 | 18.4; 2.265 |
| a G2 buffer, ms; us a product (two buffers) | 24.5; 5.990 | 24.4; 6.060 | 24.4; 6.054 | 24.5; 6.088 |
| buffer ms: median, p90, max | 18.4, 24.7, 26.9 | 18.3, 24.6, 29.1 | 18.3, 24.6, 32.3 | 18.5, 24.7, 29.6 |

Flat in n: the device's cost of a product, to 1%. Growing as n: everything else. The
gaps are one a call and the calls are one size, so their share is the same at any power
and is the one cost here that a larger file hides nothing of and a larger call removes.

Inside a call (power 21, means over 48 G1 calls): the device's last buffer ends 20 to 25
ms before the call returns, the CPU's last batch 19 to 30 ms before, the last readback 14
ms before. The next call then computes its powers on one thread (391 ms over 48 calls, 8
ms each) before either side has anything, and its first buffer takes 26.9 ms against 18.3
(27 to 30 in the 12-18 note). The longest buffer of a run is 27 to 32 ms.

Thread-ms of the device's host work at power 21, G1, over 18.3 s of calls: pack 1,545,
split 1,242, unpack 2,270, normalise 1,895, on-curve 1,248, spot checks 397: 8.6 s, under
half a thread. The CPU's ladders: 183,295 thread-ms, 10 threads' worth.

### Threads a buffer, in real contributions (device clock; every file verified)

| | G1 buffer ms | us a G1 product | G2 buffer ms | us a G2 product |
|---|---|---|---|---|
| 8,192 (shipped), power 19, 3 runs | 18.2 to 18.5 | 2.255 to 2.282 | 24.4 to 24.7 | 6.060 to 6.091 |
| 12,288, power 19, 2 runs | 23.5 to 23.9 | 1.936 to 1.957 | 29.1 to 29.9 | 4.953 to 5.082 |
| 12,288, G2 in 3 dispatches | 23.8 | 1.950 | 21.1 | 5.224 |
| 8,192, power 21, 2 runs | 18.3 to 18.4 | 2.253 to 2.261 | 24.4 | 6.054 to 6.110 |
| 12,288, power 21 | 23.4 | 1.935 | 29.7 | 4.904 |

The device is 14% faster on G1 and 19% on G2 for one constant. These runs were at load
50 to 115, where the host could not keep the device fed (busy 59 to 83%), so their wall
times say nothing either way: 31.4 s against 32.9 and 33.0 at power 21.

### What the command does beside the key scale

`bls_secret_steps contribute IN OUT none` (the key scale multiplies nothing; its file is
no contribution): 0.508, 0.653, 0.665 s at power 17 (load 10), 2.545 at power 19 (load
17), 14.44 at power 21 (load 55). At power 19 a full job's side work is 100 to 120 ms on
G1 and 130 to 155 on G2 (read, subgroup check, encode, response hash and write of the job
behind and the job ahead), 2.00 s in all, and the tail 473 ms: 640 MB/s for the read
back, conversion and hash of 302 MB. A Metal call is 348 ms on G1 and 450 on G2, so the
side thread is done first with a factor of 3 in hand, and the device does not wait for it
until the key scale is that much faster or the machine is loaded (gaps between calls at
power 19: 1 ms at load 11 to 15, 172 to 2,102 ms at load 75 to 115).

`bls_ceremony_trace sides` (a job's stages apart, load 128, so upper bounds): the response
hash 889 to 960 MB/s and the next challenge's 739 to 968 MB/s on one thread, the write of
16.8 MB 2.9 ms, the conversion 5 to 12 ms a job on 4 threads. The subgroup check is the
side thread's cost (232 ms a G1 job on 4 threads at that load against the 100 to 120 ms of
the whole side job at load 17).

### `challenge contribute` against `contribute`, Metal, back to back, s

| | contribute | challenge contribute | load |
|---|---|---|---|
| power 19, three rounds | 8.36, 7.84, 8.63 | 14.39, 14.85, 15.54 | 33 to 48 |
| power 21 | 32.75 | 123.99 | 44 to 56 |
| power 24 (the other lane's run) | 216.9 | 826.5 | 16, then loaded |

A profiled power 19 run (36.1 s, the lock's other holder building beside it): 288 calls
of 10,922 points, each one piece of one buffer on the device and 2,730 points on the pool,
46 to 58 ms a call for a buffer of 19 ms; 8.08 s of GPU time in the whole command. The
loop of `apply_key_section` reads, decodes, checks, scales, encodes, writes and hashes one
megabyte at a time on one thread of control, so the device has one buffer a call and idles
for the rest of it. Why powers 21 and 24 are 3.8x where power 19 is 1.8x is not explained.

## The device's intrinsics

`bls_secret_roof`, GPU time, median of 5, one dispatch a command buffer. Three widths:
32 threads (one SIMD group: the latency of a step), 8,192 (a shipped buffer), 65,536 (the
rate the device sustains). A chain's step is the difference of two lengths, so a thread's
load, table and store cancel.

| chain | us a step, one SIMD group | M/s at 8,192 threads | M/s at 65,536 | of its field operations at 65,536 |
|---|---|---|---|---|
| Fq product (a square is one) | 2.78 | 1,532 | 2,048 | |
| Fq addition | 0.229 | 19,792 | 24,192 | |
| Fq2 product (3 and 5) | 11.5 | 432 | 534 to 538 | 0.89 |
| Fq2 square (2 and 3) | 5.65 | 680 | 827 | 0.91 |
| G1 complete doubling (8 and 13) | 33.8 | 151 | 198 to 199 | 0.88 |
| G1 complete addition (12 and 27) | 67.3 to 69.3 | 87 to 89 | 115 to 116 | 0.81 |
| G2 complete doubling (22 and 64) | 120 to 121 | 48 | 60.3 | 0.81 |
| G2 complete addition (36 and 118) | 223 | 25.8 | 34.2 to 34.8 | 0.77 |
| G1 Jacobian doubling's operations (2M + 5S) | 32.1 | 172 | 220.8 | |
| G1 Jacobian mixed addition's operations (7M + 4S) | 48.7 | 111 | 145.5 | |
| G2 Jacobian doubling's operations | 113 | 47.8 | 69.0 | |
| G2 Jacobian mixed addition's operations | 167 | 35.4 | 44.9 | |
| G1 masked scan of 8 entries | 3.9 to 4.8 | 1,136 to 1,163 | 804 to 1,046 | |
| G1 read at the index (leaks: a price only) | 0.96 | 1,743 to 1,873 | 1,208 to 2,721 | |
| G2 masked scan | 56.9 | 86.4 | 119 | |
| Fq product beside a held table, G1 | 2.67 to 3.23 | 1,457 | 1,913 | 0.93 of the bare chain |

The last column is the rate over `1 / (products / 2,048 + additions / 24,192)`. One SIMD
group runs an addition 1.70 times slower than its operations (67.3 us against 12 x 2.78
+ 27 x 0.229 = 39.5) and a doubling 1.34 times (33.8 against 25.2): an Fq element is 12
of a thread's 128 registers, and a complete addition holds two points, its result and
its temporaries.

The shipped kernel, one dispatch, us a product:

| threads | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 | 49,152 | 65,536 | 98,304 |
|---|---|---|---|---|---|---|---|---|---|
| G1, GPU ms | 15.1 | 18.1 | 23.6 | 37.4 | 56.5 | 64.7 | 88.6 | 113.8 | 172.7 |
| G1, us a product | 3.69 | 2.21 | 1.92 | 2.28 | 2.30 | 1.97 | 1.80 | 1.74 | 1.76 |
| G2 (one dispatch), GPU ms | 36.5 | 46.2 | 56.3 | 89.3 | 111.7 | 151.5 | 209.9 | 270.9 | 397.9 |
| G2, us a product | 8.90 | 5.64 | 4.58 | 5.45 | 4.55 | 4.62 | 4.27 | 4.13 | 4.05 |

One thread's ladder alone is 13.0 ms on G1 and 31.4 on G2 (32 threads), 14.2 and 33.1 at
2,048. A thread's G1 ladder by its field operations is 1,958 x 2.78 + 3,689 x 0.229 =
6.29 ms: the kernel's latency is 2.07x that.

Where a G1 product's 2.21 us (8,192 threads) and 1.74 (65,536) go:

| | us at 65,536 | us at 8,192 |
|---|---|---|
| field operations at the roof: 1,958 / 2,048 + 3,689 / 24,192 | 1.108 | |
| the formulas as chains: 128 doublings, 75 additions, 34 products | 1.312 | 1.73 |
| the kernel with its table read at the index | 1.499 | 1.957 |
| the masked scans (the kernel less that) | 0.227 | 0.26 |
| the kernel | 1.737 | 2.21 |
| the table and the top digit, of it | 0.094 | 0.13 |

G2 at 65,536: field operations 2.754, chains 3.46, the 72 scans as a chain 0.605, the
kernel 4.13 in one dispatch (its chains and scans, 4.06: this kernel is at its formulas'
rate), 5.64 at 8,192, and 5.83 as shipped in two dispatches (22.0 + 25.7 ms: the second
builds the table again, 4.2 ms a buffer, 0.51 us a product). The scan is 0.52 to 0.61 us,
10 to 11%.

Threadgroups of 64 are the best of 32, 64, 256 and 1,024 (2.33, 2.21, 2.31, 2.86 us a G1
product at 8,192 threads).

On the CPU, one thread, the constant-time ladders at the batch sizes the Metal path
takes: G1 55.5 us at 64 points a batch and 46.7 at 256 (44.8 at 1,024 in the survey), G2
88.6 at 64 (load 80; the G2 figures at 256 and 1,024 of that run were preempted and are
not kept).

## Floors

Power 28: `N1 = 2^30` G1 and `N2 = 2^28` G2 products. A group's key scale is `N / (busy
x 1 / device + 1 / pool)` with the rates in us a product.

Today's terms, from power 19 at load 11 to 15: device 2.26 and 6.08, busy 0.93 and 0.89
of its group's calls, and the pool 11.0 and 20.8 us of wall a product (what is left of
1.99 and 5.15 us a point). The pool alone, from the survey: 4.65 and 8.90.

- **(a)** the present algorithm and kernel text at their roof: the device never idle
  (0.99), the kernel at its best width (1.74 and 4.05 us, state kept on the device
  between dispatches so a buffer stays short), the pool beside it at its own rate less the
  tenth the side threads take (5.2 and 9.9 us), the tail at the hash's own rate (154.6 GB
  at 0.96 GB/s).
- **(b)** the best constant-time algorithm I can cost from measured chains: Jacobian
  doublings and mixed additions over a table made affine on an isomorphic curve (the
  global-Z table of libsecp256k1's `ecmult_const`), scans of two coordinates, an Fq
  squaring kernel, lazy reduction in Fq2. Device 1.33 and 3.02 us (arithmetic below).

| segment, power 28, s | measured today | (a) | (b) | ratio to (a) | bound by |
|---|---|---|---|---|---|
| key scale, G1 | 1,980 to 2,140 | 1,411 | 1,147 | 1.40 to 1.52 | compute: the kernel, its width, the pool beside it |
| key scale, G2 | 1,284 to 1,382 | 777 | 626 | 1.65 to 1.78 | the same |
| read, check, encode, response hash, write | hidden beside the key scale; 1,020 s of the side threads' time | 0 | 0 | | hidden |
| between calls | 0 to 5 quiet | 0 | 0 | | |
| next challenge: read back, convert, hash | 200 to 240 | 161 | 161 | 1.25 to 1.5 | one thread of BLAKE2b |
| head, record, sync | under 1 | under 1 | under 1 | | |
| **whole** | **3,470 to 3,760** | **2,349** | **1,934** | 1.48 to 1.60 | |

The measured column's low end is 16 x the power 24 run at load 16 (204 s of key scale,
12.6 of tail), its high end power 19's quiet rates (1.99 and 5.15 us a point). The side
threads' 1,020 s is power 19's 2.00 s x 512, spread under 3,300 s of key scale.

(a), arithmetic: G1 `0.99 / 1.74 + 1 / 5.2 = 0.761`, 1.314 us, 1,411 s. G2 `0.99 / 4.05
+ 1 / 9.9 = 0.345`, 2.895 us, 777 s.

(b), the device's product from measured chains at 65,536 threads:

- G1: 128 / 220.8 + 67 / 145.5 = 1.040 (the complete formulas: 128 / 198.3 + 67 / 115.3
  = 1.226); the table, 1 doubling, 7 mixed additions on the curve where 2P is affine and
  7 entries scaled to one Z at 3M + 1S (libsecp256k1's `ge_table_set_globalz`), 0.067; the
  endomorphism 0.017; scans of 24 words an entry for 36, 0.15; what the kernel costs over
  its chains today, 14% of them, 0.16: 1.43. A squaring kernel at 0.78 of a product (234
  limb products of 300; 5 of a doubling's 7 products and 4 of an addition's 11 are
  squares) takes 0.10: **1.33 us**, against 1.74.
- G2: 64 / 69.0 + 71 / 44.9 = 2.509 (complete: 3.101); table 0.208; endomorphisms 0.123;
  scans 0.35: 3.19. Lazy reduction (an Fq2 product as 3 integer products and 2 reductions,
  Aranha et al.) takes half an Fq product off each of 681 Fq2 products, 0.17: **3.02
  us**, against 4.05 to 4.13.
- Then G1 `0.99 / 1.33 + 0.192 = 0.936`, 1.068 us, 1,147 s; G2 `0.99 / 3.02 + 0.101 =
  0.429`, 2.332 us, 626 s.

A split across the groups (the device on G1 while the pool is on G2, which is where each
is better off: the device is 2.3 to 3.0x the pool on G1 and 1.6 to 2.4x on G2) is worth
190 s at today's rates, 76 at (a) and 68 at (b); it is not in the floors.

## Candidates, with their arithmetic

Kept:

1. **Wider dispatches.** Measured above. 12,288 threads a buffer is a constant; 49,152
   and up needs the ladder cut into dispatches of a few digits with the table and the
   accumulator in device memory (1,152 B a G1 thread and 2,304 a G2 one for the table;
   today a second dispatch builds the table again, 6.1 ms of a 65,536-thread G1 dispatch,
   so five dispatches of 20 ms would give the gain back).
2. **Jacobian ladder on a global-Z table.** Chains above: a doubling 1.11x and a mixed
   addition 1.26x the complete ones on G1, 1.14x and 1.29x on G2. The formulas have
   exceptional cases (equal or opposite inputs, the identity); the CPU's ladder already
   has them, flags a ladder under a mask and redoes it, for scalars a random key reaches
   with probability about 2^-120, and blst and libsecp256k1 handle them with masked
   double-capable additions. The global-Z map changes `b`, which Jacobian formulas with
   `a = 0` never read (and the complete ones do: there `3b` would become two full
   products an addition, so it does not combine with them).
3. **An Fq squaring kernel**: 0.78 of a product at best. With the complete formulas it is
   2 of a doubling's 8 products, 0.03 us of a G1 product: only worth it under 2.
4. **Lazy reduction in Fq2**: 0.17 us of a G2 product under 2, 0.33 with the complete
   formulas (1,332 Fq2 products). It needs a 24-word value in a thread that is already
   out of registers.
5. **The scan on two coordinates** comes with 2.
6. **The pool beside the device**: its own section below.
7. **Call size**: a job of 64 or 128 response chunks for 16, the powers computed by the
   side that uses them, the next call's first piece packed while the last readback runs.
8. **The tail as a pipeline**: `hash_section_u` reads 16 MB, converts it on the pool and
   hashes it on one thread in turn, 640 to 770 MB/s; with the conversion ahead of the hash
   it is the hash's 960.
9. **Split across the groups**: 68 to 190 s for a rewrite of `process_sections`' order
   (points written out of file order, the response hash still in it).

Rejected:

- **Anything that follows the scalar**: the table read at the index (0.23 us a G1
  product, priced only), zero digits skipped or a sparse recoding, the variable-time
  shared inversion in the pool's rounds, formulas that branch on the identity. The
  public kernel's device product is 1.72 to 2.11 us against the secret one's 2.23: there
  is little to buy.
- **Window 5**: 14 fewer additions and 8 more in the table (0.05 us of a G1 product),
  against 54 scans of 15 selects for 68 of 7 (1.7x the scan, 0.16 us more) and a table
  twice the size in a thread without registers. Width 4 with odd digits is right here;
  libsecp256k1 and blst use 5 on a CPU, where a scan is a load.
- **Mixed complete additions** (Renes, Costello, Batina, algorithm 8): 11M for 12M, and
  the affine table costs an inversion a thread (about 440 products by Fermat) or the
  global-Z map, which the complete formulas cannot take.
- **Jacobian doublings with complete additions** (their remark 3): two conversions of 2M
  + 1S a digit, 6 products, to save 4 x (1 / 198.3 - 1 / 220.8) us = 4.2 products' worth.
- **Batched affine arithmetic on the device**: a thread's own inversion is 440 products;
  shared across threads it is three dispatches a round over 200 rounds.
- **Co-Z ladders**: 9M + 7S a bit (Goundar, Joye, Miyaji) against a window's 44 products
  a 4 bits.
- **Work shared across points**: every product is its own group element on its own base
  (`tau^i G` for an unknown tau), and no source I found shares anything between `x^i P_i`
  and `x^(i+1) P_(i+1)`; ptau-native multiplies each alone too. Sections 2, 4 and 5 share
  the scalar's digits (`t x^i`), which saves a recoding, 60 thread-ns a point.
- **More dimensions on G1**: BLS12-381's G1 has lambda alone; G2's four are in use.
- **Threadgroup size**: 64 is the best of four.
- **A faster disk path**: the command needs 44 MB/s in and out during the key scale.

## Ranking, seconds at power 28

From power 19's quiet rates, 3,520 s of key scale and 3,760 with the tail. Each gain is
that lever alone on today's terms (`N / (busy / device + 1 / pool)`); they do not add,
and the next column is what it is worth after the ones above it: 2,544 s of key scale
after lever 3, 1,999 after lever 4, and (b)'s 1,773 once the pool is at its own rate.
The pool's terms are the loaded machine's throughout, so a quiet Mac starts lower (about
2,920 s of key scale by the survey's pool, 52 minutes with the tail) and gains less from
lever 6.

| | lever | alone | after those above | risk | hypothesis |
|---|---|---|---|---|---|
| 1 | 12,288 threads a buffer | 458 | 458 | low: a G2 buffer of 30 ms (or 21 in three dispatches), to soak against macOS's kills | 8,192 threads leave the GPU a quarter empty; measured on the device's clock in real runs |
| 2 | the device never idle between calls | 216 (400 loaded) | 194 | low | a call of 0.35 s ends in 20 to 40 ms of readback, powers and a cold first buffer |
| 3 | the ladder cut by digits, table on the device, 49,152 threads and up | 784 with 1 | 323 | medium: more buffers, 75 to 150 MB of device state | the kernel sustains 1.74 and 4.05 us where a 12,288 buffer gets 1.94 and 4.95 |
| 4 | Jacobian ladder, global-Z table, squaring, lazy Fq2 | 780 | 545 | high: new formulas with exceptional cases on a secret path, a security review, `ct-audit` rows | complete additions run at 77 to 81% of their operations and cost 12M; the chains measure 1.26 to 1.29x |
| 5 | the tail as a pipeline | 40 to 80 | 40 to 80 | low | the hashing thread waits for each chunk's read and conversion |
| 6 | the pool beside the device at the CPU engine's rate | 654 on these terms, of which the command's own part is about a fifth: 130 | 226 | not a lane until a quiet Mac shows a gap | a thread beside the device takes 1.2x the CPU-only command's at one load: 20 threads on 12 cores, batches of 64 to 256 |
| 7 | G1 on the device while the pool is on G2 | 190 | about 70 | high | each side is better at one group |

At its floor, not worth touching: the device's cost of a product at a given width (flat
to 1% over four powers), the threadgroup size, the window, the subgroup check and the
side threads' work (hidden, with a factor of 3 in hand), the response hash, the head, the
device's host work (half a thread), the disk. The Fq product itself is taken as the roof
(2,048 M/s): no other multiplier was measured.

`challenge contribute`, apart, since the ceremony's main route is `contribute`: 826.5 s
at power 24 is 13,200 s at power 28 against 3,470. Giving it `process_sections`' shape
(jobs of 16 chunks or more, read ahead and written behind) is worth about 9,700 s on that
route for a port, low risk.

## Lanes, in order

1. **Calls and buffers** (levers 1 and 2): threads a buffer swept from 8,192 to 16,384
   in real power 21 runs with G2 in two and three dispatches; `KEY_GROUP` at 64 and 128;
   a call's powers off the one thread. Gate: the device's busy share over 97% and 1.95 us
   a G1 product on its clock, files verified under snarkjs, no killed buffer in a power
   24 run. About 650 s (the two together, the pool as it is).
2. **State on the device** (lever 3): table and accumulator in device memory, dispatches
   of a few digits over 49,152 to 98,304 threads. 323 s. It also ends G2's second table.
   Built: lane 2 below.
3. **The tail** (lever 5). 40 to 80 s.
4. **The Jacobian kernel** (lever 4), G1 first. 545 s, after a design note on the
   exceptional cases that the security lane reads.
5. **The pool beside the device** (lever 6), only as a measurement on a quiet Mac first:
   `cpu share` thread-ms a point against the CPU-only command's at `RAYON_NUM_THREADS` 8
   to 12, `SIDE_THREADS`, `G16_BLS_METAL_HOST_THREADS` and `CPU_TASK`. About 130 s if the
   factor of 1.2 holds there.
6. Not proposed: lever 7.

Apart: `challenge contribute` on the shared pipeline.

## Lane 1 as built: buffers of 12,288 threads by the device's clock, calls of 64 MB

The same day, on main at `c6d7e38b` (the secret-memory work is in: the ladders and the
threads that drive the device are on locked stacks, a product in 1,024 is sampled) plus
this lane. The Mac was at load 13 to 270 throughout, so the device's own clock and counts
carry the result again and every wall time has its load beside it. Old and new are the two
builds of `bls_secret_steps` run in turn on one input, pinned entropy. Every timed file
was read back by `snarkrs powersoftau verify` (exit 0, 90 of 90 of the probe's), old and new wrote the
same bytes at power 19 (`cmp`, three builds of the lane against the base) and for a `zkey
contribute`, and a power 19 file of the new command line passed snarkjs 0.8.1.

What changed:

1. **A command buffer is 12,288 threads where the device runs them well**, G2's ladder in
   three dispatches there. A contribution starts as before (8,192 threads, G2 in two) and
   reads each buffer's `GPUEndTime - GPUStartTime`. When a full narrow buffer says a wide
   one would be through in 36 ms at the same time a thread and a digit, the next call's
   pieces are wide; after four wide pieces the wide shape is kept if its fastest buffer was
   through in 30 ms and took the device less a product than the narrow one, and dropped
   for good if not (`Width`, `secret.rs`). Under `Share::Fixed` or with a variable set the
   shape is a function of the count alone, as before.
2. **A phase 1 call is 64 MB of points** on this engine and 16 on every other
   (`KeyScale::secret_megabytes`; `KEY_GROUP` is unchanged for the CPU, CUDA, BN254 and a
   beacon). A call's boundary costs the device 18 to 25 ms, which was 5 to 9% of a 0.35 s
   call and is 2 to 3% of a 1.2 s one.
3. **Each side makes the powers of what it takes**, a piece's on the worker that packs it
   and a batch's on the thread that runs it, as the CPU engine does. A call's worth at
   once was 2.8 ms before either side had anything at this tip (34 ms over 12 calls; the
   8 ms above was before the merge) and 5.6 MB of locked pages a 16 MB call, which at 64
   MB would be 22.4.
4. **A call has scratch for four pieces** and a worker waits for a readback past that,
   and a piece is the whole buffers nearest 32,768 thread-dispatches (three of G1's wide
   ones, one of G2's). Before, a worker made new scratch whenever the readbacks were
   behind, and the other group's stayed locked beside it.

### Threads a buffer, the base build under its variables, power 19, device clock

| threads | G1 buffer ms | us a G1 product | G2 in two: buffer ms | us a product | G2 in three: buffer ms | us a product |
|---|---|---|---|---|---|---|
| 8,192 | 18.3 to 18.5 | 2.257 to 2.269 | 24.5 | 6.031 to 6.127 | 17.3 | 6.352 |
| 10,240 | 20.8 to 20.9 | 2.046 to 2.054 | 27.1 | 5.392 | 19.1 | 5.597 |
| 11,264 | 22.5 | 2.015 | | | 20.2 | 5.394 |
| 12,160 | 23.5 | 1.949 | | | 20.5 | 5.269 |
| 12,288 | 23.4 to 23.6 | 1.936 to 1.945 | 29.2 to 29.7 | 4.863 to 4.951 | 20.7 to 21.0 | 5.159 to 5.181 |
| 12,800 | 24.3 | 1.913 | | | 21.1 | 5.119 |
| 13,312 | 33.4 | 2.512 | | | 29.7 | 6.723 |
| 14,336 | 36.2 | 2.534 | 46.1 | 6.466 | 30.9 | 6.666 |
| 16,384 | 40.6 to 41.0 | 2.526 | 55.2 | 6.846 | 33.7 | 6.319 |

A buffer's time is its mean over a run. The GPU is full between 12,800 and 13,312
threads: past that a buffer takes 1.4 times as long for 4% more threads, and a product
more than it does at 8,192. That is the dip at 16,384 and 24,576 in the kernel's table
above; why the second wave costs that much was not looked into. 12,288 is 4% under the
edge and 1.2% slower a product than 12,800. G2 in two dispatches at 12,288 is 5% faster
than in three and was not taken: its buffers are 29.2 to 29.7 ms with a longest of 30.3
to 32.7, against 21 ms.

### Before and after

| | power 17 | 19 | 21 | 24 |
|---|---|---|---|---|
| us a G1 product, device: before | 2.249 to 2.298 | 2.254 to 2.262 | 2.259 to 2.275 | 2.287 |
| after | 2.083 to 2.107 | 2.024 to 2.033 | 1.939 to 1.960 | 1.934 |
| us a G2 product, device: before | 5.979 to 6.086 | 5.984 to 6.014 | 6.008 to 6.109 | 6.107 |
| after | 5.985 to 6.021 | 5.697 to 5.773 | 5.286 to 5.301 | 5.190 |
| device busy, first start to last end: before | 85.1 to 91.6% | 88.6 to 91.7% | 77.6 to 92.1% | 78.4% |
| after | 86.0 to 96.4% | 90.4 to 95.3% | 96.6 to 97.5% | 97.2% |
| key scale calls: before, after | 7, 5 | 19, 7 | 73, 19 | 577, 145 |
| gaps over 1 ms: before, after | 6 to 9, 4 | 23 to 26, 5 to 6 | 88 to 97, 23 to 24 | 715, 183 |
| wall s, before: min, median | 2.034, 2.079 | 7.401, 7.690 | 28.28, 33.63 | 291.9 |
| after | 1.855, 1.922 | 6.729, 6.901 | 25.10, 25.75 | 208.0 |
| load | 25 to 68 | 24 to 65 | 31 to 84 | 127 to 53 before, 29 to 51 after |
| peak footprint MB: before, after | 198 to 205, 212 to 231 | 222 to 237, 376 to 392 | 240 to 242, 443 to 454 | 248, 459 |

Three rounds a power, old and new in turn, but for power 24, one run each, the old one
under three times the load (the other lane's 216.9 s at load 16 is the fairer before).
Power 24 was run on the build before the last one, which cut a section of fewer than 16
jobs into 16 MB calls; at power 24 no section is that short, so the two make the same
calls there. None of its 8,276 buffers failed an attempt (the line `with_retry` prints; a
piece run again after a bad readback prints nothing and the file verified); the longest
was 37.6 ms, a call's first, and 90% were under 24.0. No run of the lane printed a failed
attempt.

The device's cost of a product at the small powers is a mix: a contribution's first call
of each group is narrow and the next is the trial, and at 64 MB a call that is one G1 call
in four at power 19 and the one G2 call there is at power 17. The shape is not kept
between processes.

Call size on the build before the rule, where the variable set it for every section
(load 60 to 120, so wall times are loose):

| MB a call | power 17, wall s | 19 | 21 | 21: device busy | 21: of a call with no buffer running, G1 and G2 |
|---|---|---|---|---|---|
| 16 | 2.27, 2.39, 2.97 | 9.07, 10.00 | 40.35, 39.59 | 69.8, 65.6% | 26 to 32%, 20 to 25% |
| 32 | | 7.83, 9.64 | 34.28, 30.54 | 82.7, 88.2% | 9 to 10%, 9 to 10% |
| 64 | 2.72, 2.75, 2.21 | 8.46, 9.24 | 27.17, 30.18 | 96.8, 93.8% | 3 to 6%, 3% |

A loaded machine stretches the boundary (the CPU's last batches and the readbacks are
late), so the larger call is worth more the busier the Mac is. The first version of the
lane kept 16 MB for sections under 16 calls, to spare a small file the longer first read
and check (the head is 0.12 to 0.23 s for 0.07 to 0.12); the table says the device's time
is worth more than that from power 19 up and no less at 17, so the rule went.

The command line itself at power 21, five rounds in turn at load 39 to 63: 31.68, 31.69,
32.46, 32.49 and 32.55 s before (median 32.46), 26.30, 26.57, 28.81, 29.73 and 36.22 after
(median 28.81; the first two rounds of each were verified, and nothing was seen to explain
the last). Its power 19 file is the one snarkjs 0.8.1 passed (`Powers of Tau Ok!`).

Phase 2 on the same kernel (`zkey contribute`, `js_16x16_d32`, two calls): 0.960 and 1.297
s before, 0.843 and 1.267 after, the same bytes.

### Memory

A job's points are held twice and its encoded copy once, so 64 MB calls add 150 to 210 MB
of footprint from power 19 up (the table) and nothing that is locked.

Locked bytes: the engine says 64 MB as before (`secret_bytes`; the command locks 78.5 MB
with 12 threads) and now keeps to it by its counts: four pieces of at most 36,864 G1
points at 352 bytes (scalar, split, the device's result and the readback's copy of it)
are 51.9 MB, and the four host threads' stacks and ladder scratch 4.8
(`pieces_fit_the_locked_bytes`). Measured as the most locked at one time in a power 21
contribution, with the session's own trial lock of its need left out (a probe build, load
135 to 250, where readbacks run late): 71.9 MB with the old shapes and no call's scalars,
so about 77.5 with them as the base build has it; 85.3 MB with 12,288-thread pieces of
four buffers and scratch made on demand, which is over what was asked for; 52.5 MB as
built. The CPU engine's need is untouched: it never held a call's scalars, and its calls
are still 16 MB.

### Power 28, an estimate

Not run. 16 x the power 24 run is 3,328 s, 55.5 minutes, at load 29 to 51: 3,072 s of key
scale (1.736 us a G1 point and 4.501 a G2 one, both sides) and 245 of tail. By the model
above with the pool's rates of power 19 at load 11 to 15 (11.0 and 20.8 us), the device
at 1.934 and 5.190 and busy 0.972: G1 `0.972 / 1.934 + 1 / 11.0 = 0.594`, 1.685 us, 1,809
s; G2 `0.972 / 5.190 + 1 / 20.8 = 0.235`, 4.248 us, 1,140 s; 2,949 s and 3,150 to 3,190
with the tail, 53 minutes, where the same terms gave 3,760. So **53 to 56 minutes at
loads of 11 to 51 where it was 58 to 63**, and about 43 on a quiet Mac if the pool reaches
the survey's rate (2,390 s of key scale), where it was about 52. The gain is 570 to 610 s
on the model's terms against the 650 the lane was costed at.

### Smaller GPUs

Nothing wider is sent until the device has shown its time. A full 8,192-thread buffer has
to be under 24 ms on G1 and 36 on G2 (two dispatches; the wide one is cut in three) for
the trial, which four pieces decide and whose call runs out wide either way (up to 57
buffers of G1), and the wide shape is kept only at 30 ms a buffer or less and fewer
nanoseconds a product. On this Mac the numbers are 18.4 ms then
23.6, and 24.5 then 21.0. A GPU with half the cores is over 24 ms at 8,192 and never
tries; one that passes the first test and is full under 12,288 threads (as this one is at
13,312, where a product costs 1.3 times one at 12,288) fails the second and goes back
for the rest of the process. So an M1 keeps today's buffers exactly. It is not made
safer either: an 8-core GPU's 8,192-thread buffer was long before this lane and still is,
and a rule that narrows below 8,192 by the same clock is the obvious next step for it. No
GPU but the M2 Max was run; the rule is held by a unit test on made-up clocks
(`width_follows_the_devices_clock`).

### Tried and rejected, or not taken

- **12,288 threads as a constant**: 1.5 times the buffer on a device already full at
  8,192. The clock rule costs a contribution its first call of each group at the old rate.
- **G2 at 12,288 in two dispatches**: 4.86 to 4.95 us against 5.16 to 5.18, with buffers
  of 29.2 to 29.7 ms and a longest of 32.7.
- **12,800 threads**: 1.913 us against 1.936 to 1.945, 4% from the edge at 13,312.
- **14,336 and 16,384**: 2.53 us a G1 product, worse than 8,192.
- **Wide pieces of four buffers** (49,152 G1 points, 17.3 MB each in a readback): 85.3 MB
  locked at one time under load. Three buffers and four pieces of scratch: 52.5.
- **16 MB calls in short sections**: above.
- **Calls of 95 MB**, the most one slab takes: the boundary is already 2 to 3% of a call
  at 64, and a job is held three times over.
- **The next call's first piece made ready while the last readback runs**: it needs two
  calls in flight across the `KeyScale` seam and three jobs of points. Not built; it is
  what is left of the boundary.
- **A call's powers on the pool**: they were, and took 2.8 ms; making them by the piece
  removes the wait and the locked pages together.

### Not tested

- A quiet Mac, a power 28 run, a run longer than 292 s, any other GPU.
- The width rule's second test on a real device that fails it.
- `challenge contribute`: its calls are one megabyte, no piece of them fills a buffer, so
  the rule never tries and it runs as before. Not timed.
- BN254 and the CPU and CUDA engines were not timed: their code is as it was (the new
  trait method's default is the old constant), their tests pass, and the CUDA crate was
  only type-checked without its feature.
- wasm32: `snarkrs-ceremony` and `snarkrs-msm` were type-checked for it, nothing run.
- The side threads at 64 MB a job on a quiet machine: under load 60 to 110 the gaps
  between calls sum to 0.1 to 0.5 s at power 21 either way.

## Lane 2 as built: the table kept on the device, and a third shape of buffer

The same day, on `afe20fc7` plus this lane. The Mac was at load 9 to 216 throughout, so
the device's own clock and counts carry the result once more, and every wall time has its
load beside it. Old and new are two builds of `bls_secret_steps` run in turn on one input,
pinned entropy. Every timed file was read back by `snarkrs powersoftau verify` (exit 0, 92
of 92 of the probe's), old and new wrote the same bytes at powers 17, 19, 21 and 24 (one
hash a power over 12, 12, 66 and 2 runs, every shape under the variables among them), and
a power 19 file of the new command line passed snarkjs 0.8.1 (`Powers of Tau Ok!`). No
run printed a failed attempt.

What changed:

1. **A cut ladder's table stays on the device.** The dispatch of the top digit stores the
   point's odd multiples in a buffer of the piece's and the later ones load them, where
   each built the table again (`bsec_mul`, `SecretKernels::tables`). The table is public,
   the input point's multiples, so the buffer is ordinary shared memory: two a group, one
   a piece on the device. A ladder in one dispatch touches none. A killed or refused piece
   starts again from the first dispatch as before.
2. **The table and the point it is built from are the first dispatch's alone.** Moving the
   point and its double into the branch that builds the table took 6% off a G1 product in
   one dispatch (1.82 us for 1.93 at 12,288 threads, 2.06 for 2.27 at 8,192): the ladder's
   loop holds two fewer points. Not looked for; it came with 1.
3. **A third shape of command buffer a group**, by the same clock rule: 65,536 threads
   with the ladder in six dispatches on G1 and 36,864 with the ladder in ten on G2
   (`SecGroup::SHAPES`, `Width`). A contribution's first call of a group is narrow, its
   second the 12,288-thread trial, its third the trial of these. A piece is one such
   buffer.
4. **A readback unpacks and normalises 1,024 points at a time**, so the device's residues
   are locked a second time by the chunk and not by the piece: 208 bytes a G1 point for
   352 and 352 a G2 point for 640. That is what lets four pieces of 65,536 fit.
5. **The queue counts the device's part in multiples of what fills it** (12,288 threads)
   where a buffer is wider, and a call's first piece is that much, so the device has work
   while a whole buffer is packed. A ladder's uneven dispatches are the longer ones last,
   the first having the table to build.

### The kernel cut, by the probe

`bls_secret_roof cut`, GPU time, median of 5, a ladder in k command buffers of one dispatch
each, us a product by the sum of the k medians and the longest buffer in ms. `rebuilt` is
the kernel with its table built in every dispatch, as before this lane; `kept` is the
shipped one; `far` scans the table in device memory and never loads it. Each cut ladder's
results were held to the one-dispatch kernel's, byte for byte.

| G1, us a product; longest buffer ms | 1 | 3 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| 12,288 threads, rebuilt | 1.919; 23.6 | 2.040; 8.7 | 2.219; 5.8 | 2.272; 5.0 | 2.451; 4.3 |
| kept | 1.815; 22.3 | 1.816; 7.6 | 1.791; 4.5 | 1.806; 3.9 | 1.802; 3.2 |
| far | 1.856; 22.8 | 1.802; 7.7 | 1.788; 4.4 | 1.774; 3.9 | 1.769; 3.2 |
| 49,152, rebuilt | 2.019; 99.2 | 1.943; 33.2 | 2.082; 21.5 | 2.169; 19.1 | 2.311; 16.6 |
| kept | 1.818; 89.4 | 1.655; 28.4 | 1.640; 16.4 | 1.627; 14.1 | 1.623; 11.7 |
| far | 1.907; 93.7 | 1.667; 28.3 | 1.644; 16.7 | 1.645; 14.4 | 1.629; 11.8 |
| 65,536, rebuilt | 1.961; 128.5 | 1.951; 44.3 | 2.028; 28.9 | 2.091; 24.7 | 2.239; 21.2 |
| kept | 1.758; 115.2 | 1.640; 36.9 | 1.614; 21.8 | 1.612; 18.7 | 1.598; 15.3 |
| far | 1.976; 129.5 | 1.650; 37.6 | 1.614; 22.3 | 1.631; 18.9 | 1.611; 15.8 |
| 98,304, rebuilt | 1.981; 194.8 | 1.928; 67.6 | 2.042; 42.6 | 2.087; 36.9 | 2.236; 31.4 |
| kept | 1.873; 184.2 | 1.638; 56.4 | 1.572; 31.4 | 1.607; 27.8 | 1.569; 22.6 |
| far | 1.872; 184.0 | 1.632; 55.6 | 1.596; 32.3 | 1.606; 27.8 | 1.594; 23.8 |

| G2, us a product; longest buffer ms | 2 | 3 | 6 | 10 | 14 |
|---|---|---|---|---|---|
| 8,192 threads, rebuilt | 5.977; 24.6 | 6.295; 17.7 | 7.256; 10.2 | 8.577; 7.8 | 9.911; 7.8 |
| kept | 5.597; 24.1 | 5.605; 16.6 | 5.593; 9.3 | 5.599; 5.0 | 5.606; 5.0 |
| far | 5.480; 23.6 | 5.519; 16.5 | 5.467; 9.1 | 5.444; 4.9 | 5.427; 4.9 |
| 12,288, rebuilt | 4.866; 30.1 | 5.139; 21.9 | 5.956; 12.6 | 7.048; 9.5 | 8.124; 9.5 |
| kept | 4.596; 29.7 | 4.596; 20.4 | 4.643; 11.3 | 4.698; 6.4 | 4.738; 6.4 |
| far | 4.549; 29.5 | 4.533; 20.2 | 4.532; 11.1 | 4.522; 6.2 | 4.506; 6.1 |
| 36,864, rebuilt | 5.927; 109.3 | 5.322; 69.3 | 5.784; 38.3 | 6.766; 27.5 | 7.881; 31.4 |
| kept | 5.062; 99.8 | 4.672; 60.7 | 4.401; 32.6 | 4.417; 18.0 | 4.399; 17.7 |
| far | 5.256; 103.0 | 4.578; 63.8 | 4.314; 32.6 | 4.321; 17.6 | 4.292; 17.2 |
| 49,152, rebuilt | 5.768; 143.2 | 5.577; 94.8 | 5.809; 51.4 | 6.770; 37.0 | 7.800; 37.6 |
| kept | 5.151; 128.1 | 4.558; 81.1 | 4.436; 43.3 | 4.408; 23.9 | 4.436; 23.7 |
| far | 5.165; 138.1 | 4.621; 81.3 | 4.334; 43.2 | 4.325; 23.5 | 4.335; 23.4 |

The probe ran at load 48 to 108; a first run of it on the kernel's text before it was
rewritten, the table's store and load spliced in (load 37 to 59, `REPS=5`), had the kept
kernel at 1.71 to 1.73 us a G1 product for 65,536 threads in five or six dispatches and
1.92 in one of 12,288, so the scope change of item 2 is in the rows above and not in the
cut. The columns whose buffers are over 100 ms are loose, their medians up to a fifth over
their bests; in that first run the system killed one-dispatch G2 ladders of 24,576 threads
and up (111 ms and more) three times of three.

So the hypothesis holds. With the table kept a cut costs nothing at any width, where each
cut cost the old kernel 0.06 to 0.09 us of a G1 product and 0.27 of a G2 one, and a wide
dispatch cut short runs under the wide kernel's own rate: 1.61 us a G1 product for 65,536
threads in six buffers of 19 ms against 1.76 in one of 115, and 1.82 for the 12,288 that
fill the GPU. G2's gain is mostly the second and third tables (5.14 to 4.60 at 12,288
threads in three), and its width adds 4% (4.42 at 36,864 in ten).

### Shapes in real contributions, power 21, device clock

us a device product over the full calls from a group's third on (the first is narrow, the
second a trial), the median of a run's calls, and the longest buffer among them. Shapes
other than the rule's are under `G16_BLS_CER_SECRET_THREADS_G1`/`_G2` and
`G16_BLS_METAL_SECRET_PHASES_G1`/`_G2`, which fix every call.

| G1: threads x dispatches | us a product | longest buffer, ms | 4 pieces locked, MB |
|---|---|---|---|
| 12,288 x 1, before | 1.917 to 1.953 | 24.9 | 51.9 |
| 12,288 x 1, the table's scope | 1.820 to 1.827 | 23.5 | 30.7 |
| 12,288 x 5 | 1.80 to 1.83 | 5.4 | |
| 49,152 x 6 | 1.63 to 1.65 | 19.1 | 40.9 |
| 57,344 x 6 | 1.64 to 1.65 | 17.8 | 47.7 |
| 61,440 x 6 | 1.61 to 1.63 | 19.2 | 51.1 |
| 65,536 x 5 | 1.59 to 1.60 | 27.0 | 54.5 |
| **65,536 x 6** | **1.58 to 1.61** | 19 to 23 | 54.5 |

| G2: threads x dispatches | us a product | longest buffer, ms | 4 pieces locked, MB |
|---|---|---|---|
| 12,288 x 3, before | 5.12 to 5.17 | 22.6 | 31.5 |
| 12,288 x 3, the table kept | 4.59 to 4.62 | 20.7 | 17.3 |
| 36,864 x 8 | 4.36 to 4.40 | 30.3 | 51.9 |
| 36,864 x 9 | 4.34 to 4.43 | 28.7 | 51.9 |
| **36,864 x 10** | **4.34 to 4.46** | 20 to 26 | 51.9 |
| 40,960 x 10 | 4.64 to 4.69 | 22.9 | 57.7 |
| 49,152 x 10 | 4.32 to 4.36 | 26.6 | 69.2 |
| 65,536 x 14 | 4.21 to 4.23 | 31.9 | 92.3 |

The last column is four pieces' scalars, splits and results at 208 and 352 bytes a point
(352 and 640 before item 4); the threads that drive the device add 4.8 MB, and the engine
says 64. The widths are not monotonic on this GPU: G2 at 40,960 threads is slower a product
than at 12,288, and G1 at 57,344 no faster than at 49,152. Why was not looked into (the
same unexplained steps as 13,312 to 24,576 in lane 1). A contribution's first call of a
group, 8,192 threads, takes the device 2.06 to 2.07 us a G1 product for 2.25 to 2.30 and
5.63 to 5.65 a G2 one for 6.00 to 6.06.

### Before and after

Three rounds a power of the build as it is, old and new in turn, with three more rounds
of the old one from earlier in the session; power 24 one run each in turn. The device's
time a product is over the whole run, so the narrow first call and the trials are in it.

| | power 17 | 19 | 21 | 24 |
|---|---|---|---|---|
| us a G1 product, device: before | 2.098 to 2.145 | 2.025 to 2.057 | 1.948 to 1.982 | 1.964 |
| after | 1.878 to 1.931 | 1.780 to 1.794 | 1.652 to 1.670 | 1.610 |
| us a G2 product, device: before | 6.005 to 6.239 | 5.698 to 5.738 | 5.281 to 5.312 | 5.199 |
| after | 5.628 to 5.724 | 5.288 to 5.369 | 4.663 to 4.699 | 4.466 |
| key scale s, before: min, median | 1.630, 1.730 | 5.948, 6.393 | 23.27, 24.45 | 182.2 |
| after | 1.539, 1.562 | 5.680, 6.089 | 22.10, 22.71 | 165.7 |
| wall s, before: min, median | 1.888, 2.068 | 6.830, 7.743 | 25.35, 29.12 | 202.5 |
| after | 1.792, 1.808 | 6.786, 8.577 | 29.81, 32.69 | 189.8 |
| device busy, first start to last end: before | 66.3 to 94.9% | 84.0 to 96.3% | 82.2 to 98.1% | 97.5% |
| after | 88.7 to 93.8% | 79.5 to 93.1% | 57.1 to 88.2% | 93.6% |
| load | 42 to 109 | 41 to 109 | 57 to 118 | 24 to 76 before, 58 to 51 after |
| peak footprint MB: before, after | 216 to 229, 369 to 390 | 373 to 394, 548 to 574 | 432 to 450, 633 to 670 | 435, 677 |

The wall times of those rounds at powers 19 and 21 are the machine's: one new run at
power 21 took 44.5 s with the device busy 57% of it and 24.0 s inside the key scale, the
side threads and the tail starved at load 57 to 93. Every power 21 run of the session,
any round, by the build it ran:

| power 21 | runs | key scale s: min, median, max | wall s at load under 50: runs, min, median | us a point, both sides: G1, G2, medians | device busy, median |
|---|---|---|---|---|---|
| before | 14 | 22.0, 24.2, 25.8 | 4: 24.2, 25.1 | 1.760, 4.496 | 96.4% |
| after, the three shapes | 22 | 18.8, 21.5, 25.9 | 11: 20.9, 23.8 | 1.558, 4.048 | 94.2% |
| of those, the build as it is | 10 | 19.6, 21.3, 24.0 | 5: 21.6, 23.8 | 1.540, 4.008 | 95.2% |

The new builds' best are 20.86, 20.90, 21.62 and 21.74 s at load 18 to 60, the device busy
97.1 to 97.3% of the span; the old one's are 24.17, 24.22 and 25.35 at load 24 to 57. So
the key scale is 11% shorter by its medians and the command 5 to 14%, as the load lets it.

Inside the calls that run the widest shape (the median over a run's full calls from a
group's third on, power 21, the three rounds above, load 57 to 108, and power 24):

| | G1 before | G1 after | G2 before | G2 after |
|---|---|---|---|---|
| us a device product | 1.919 to 1.953 | 1.597 to 1.612 | 5.139 to 5.163 | 4.413 to 4.462 |
| a call of 64 MB, ms | 1,178 to 1,287 | 1,064 to 1,142 | 1,466 to 1,648 | 1,369 to 1,501 |
| of a call with a buffer running | 96.3 to 98.3% | 93.4 to 95.2% | 97.5 to 98.3% | 94.5 to 97.4% |
| of the points, the pool's, permille | 86 to 138 | 68 to 86 | 114 to 196 | 85 to 130 |
| power 24: us a device product; a call, ms | 1.949; 1,146 | 1.601; 1,002 | 5.156; 1,372 | 4.435; 1,413 |
| power 24: a buffer running; the pool's permille | 98.4%; 173 | 97.9%; 121 | 97.8%; 261 | 95.8%; 123 |

So the device does a G1 product in 17% less time and a G2 one in 14% less, and a call is
shorter by less: 10 to 15% on G1 and 7 to 10% on G2 at power 21, 13% on G1 at power 24.
The pool beside the device does the same points a second, so a smaller part of a faster
call, and a piece is now 65,536 or 36,864 points, which a loaded host packs, and reads
back at a call's end, later than it did 36,864 or 12,288: a G2 call's last buffer ends 45
ms before the call does at power 24, where it was 6. At power 24 the G1 key scale took
97.3 s for 113.2 and the G2 one 68.3 for 69.0, a G2 call 3% longer: the pool did 132
permille of the G2 points in the new run for 230 in the old, under loads (58 falling to
51, and 24 rising to 76) that do not let one pair of runs say how much of that is the
build. The command line on a fresh power 24 file, whose output both of those runs read,
took 177.4 s at load 40 to 58.

The longest buffer of the power 24 run was 31.4 ms, a G2 one, and 90% were under 18.3;
none of its 10,462 failed an attempt.

### Memory

Locked: the engine says 64 MB as before (`secret_bytes`; the command asks for 78.5 with 12
threads) and keeps to it by its counts: four pieces of at most 65,536 G1 points at 208
bytes are 54.5 MB and the four host threads' stacks and scratch 4.8, a readback's chunk
of residues within the latter (`pieces_fit_the_locked_bytes`). Measured as the most the
process had locked at one time in a power 21 contribution, the CPU ladders' threads
included, with the session's own trial lock of its need left out (a probe build, two runs
each in turn, load 49 to 66): 51.0 and 55.0 MB before, 62.1 and 62.1 after, of the 78.5
asked for. Without item 4 a 65,536-point piece under the variables locked 85.8 MB of
them.

Not locked, and new: the tables, 1,152 bytes a G1 thread and 2,304 a G2 one, two buffers a
group sized for a piece and kept between calls, the other group's freed when a group
starts: 151 MB on G1 and 170 on G2 at the widest shapes, 57 MB on G2 at 12,288 threads and
75 at 8,192 in two dispatches (16,384 points a piece), none on G1 in one dispatch. They
are the input points' odd multiples. Peak footprint is 140 to 240 MB over the build
before (the table above), 677 MB at power 24.

### Power 28, an estimate

Not run. 16 x the power 24 run is 3,037 s, 50.6 minutes, at load 51 to 58 (2,651 s of key
scale and 305 of tail), where 16 x the old build's run of the same hour is 3,240 s, 54.0
minutes, at load 24 to 76; 16 x the command line's 177.4 s is 2,838 s, 47.3 minutes, at
load 40 to 58. By lane 1's model with its pool (11.0 and 20.8 us), the device at 1.610
and 4.466 and busy 0.936 as that run had it: G1 `0.936 / 1.610 + 1 / 11.0 = 0.672`, 1.488
us, 1,597 s; G2 `0.936 / 4.466 + 1 / 20.8 = 0.258`, 3.881 us, 1,042 s; 2,639 s and 2,840
to 2,940 with the tail, where the same terms gave 2,949 and 3,150 to 3,190. With the
device busy 0.972, which lane 1 had at power 24 and this build at power 21 at load 18 to 60:
G1 `0.972 / 1.610 + 0.0909 = 0.695`, 1.439 us, 1,546 s; G2 `0.972 / 4.466 + 0.0481 =
0.266`, 3.763 us, 1,010 s; 2,556 s and 2,760 to 2,800 with the tail. So **46 to 51 minutes
at loads of 11 to 58 where it was 53 to 56**, and about 39 on a quiet Mac if the pool
reaches the survey's rate (G1 `0.972 / 1.610 + 1 / 4.65`, 1.221 us, 1,311 s; G2 `0.972 /
4.466 + 1 / 8.9`, 3.030 us, 813 s; 2,125 s of key scale), where it was about 43. The gain
is 310 to 390 s on the model's terms against the 323 the lane was costed at, and 200 s in
the one pair of power 24 runs, 16 x 12.75.

### Smaller GPUs

The rule is lane 1's, walked one shape further: the third is tried only from a second
that was kept, by the same two tests, and a shape that is dropped ends the trials. A GPU
that never kept 12,288 threads is never sent these. One that kept them is always tried:
its 12,288-thread buffer was through in 30 ms, and the first test expects the third
shape's buffers at 0.89 of that on G1 and 0.90 on G2, under its 36 ms. So such a device
runs four pieces of the third shape, 24 buffers of G1 or 40 of G2, before the verdict,
and on one that is full well under these widths they are longer than expected, as 13,312
threads were 1.4 times 12,288 here: up to about 38 ms a buffer for those four pieces,
where lane 1's trial already allowed 36. Past the trial the longest buffer a device is
sent is where it was, 30 ms by its own clock.

What every device gets, the M1 included: G2's second dispatch reads the table (5.60 us a
product for 5.98 at 8,192 threads in two dispatches by the probe here), G1's one dispatch
is the 6% shorter of item 2, the readback locks less, and G2 keeps two tables of 38 MB.
No GPU but the M2 Max was run; the rule is held by a unit test on made-up clocks
(`width_follows_the_devices_clock`).

### Tried and rejected, or not taken

- **The table scanned where it lies** (`far` above), never loaded into the thread: 4.32
  us a G2 product for 4.42 at 36,864 threads in ten and 4.53 for 4.60 at 12,288 in three
  by the probe, nothing on G1 at 65,536. Not taken: a ladder in one dispatch has no table
  on the device, so the kernel would have two scans, and the one it has is the text the
  constant-time audit read. About 2% of G2's device time is there.
- **G2 at 49,152 threads in ten or 65,536 in fourteen**: 4.32 to 4.36 and 4.21 to 4.23 us
  a product, pieces of 17.3 and 23.1 MB, 69 and 92 MB for four, and 82.5 MB measured locked
  for the 78.5 asked. Within 64 MB only with two or three pieces a call, which leaves a
  loaded host nothing between the piece on the device and the one being read back. 4.22
  for 4.44 is 5% of G2's device time, about 40 s at power 28 on the model's terms.
- **G1 wider than 65,536**: 98,304 threads in eight are 1.57 us by the probe for 1.61, a
  piece of 20.4 MB; 73,728 is 15.3 MB a piece, 66 MB for four with the threads.
- **65,536 threads in five dispatches**: 1.59 to 1.60 us, the same, with buffers of 27 ms.
- **G1's 12,288-thread ladder cut in five**: 1.80 to 1.83 us against 1.82, five times the
  buffers.
- **The device's last pieces halved by what fills it** (49,152, 24,576, 12,288 points at a
  call's end for one of 65,536): 1.605 to 1.607 us a G1 device product against 1.580 to
  1.590, and calls of 942 to 1,044 ms against 930 to 1,092, three rounds in turn.
- **The device's part to the point** where a buffer is wide, in place of whole multiples of
  12,288: the pool's last batch ends 31 to 35 ms before the call for 64 to 94, and the key
  scale took 19.3 to 22.5 s against 19.65 to 21.5 over four rounds in turn, two each way;
  in the round where the load rose the pool was the last by 55 ms.
- **Three of a call's first pieces small** (12,288, 24,576, 49,152): not run. Costed at 13
  ms more of the device a call for 12 less before its first buffer; only the first is a
  grain.
- **More than 64 MB locked**: not proposed. What it would buy is the second item.

### Not tested

- A quiet Mac, a power 28 run, a run longer than 203 s, any other GPU.
- Power 24 more than once a build: the G2 key scale's 68.3 s for 69.0 there is one pair.
- A killed command buffer in the middle of a cut ladder in a real run: none was killed.
  The piece runs again from its first dispatch by the code that ran before, which the
  injected faults of `a_wrong_store_is_run_again` exercise from the host.
- The rule's second test on a real device that fails it, at either step.
- What decides the device's share of a run's span under load. The new build's was 57 to
  95% in the loaded rounds and 97% in the quieter ones, the old one's 82 to 98%.
- `challenge contribute`: its calls are one megabyte and no piece fills a buffer, so the
  rule never tries. Its G2 ladders, in two dispatches, now keep their table. Not timed.
- BN254: its queue is the one changed, with a grain of a whole buffer, where the code
  takes the paths it took; its tests pass. The CPU and CUDA engines are untouched.
- Phase 2 on this kernel (`zkey contribute`): the ceremony's tests pass; not timed.

## The pool beside the device

At power 19, load 11 to 15, the pool's threads spent 42,918 thread-ms in G1 ladders over
4,178 ms of calls (10.3 threads busy) for 369,760 products: 116 thread-us a product, and
28,581 for 129,019 G2 products, 221. One thread alone does a G1 product in 46.7 us at 256
a batch, and the survey's CPU engine did one in 4.65 us of wall on the whole pool, 55.8
thread-us (106.8 on G2), at loads it gave as 10 to 19. On those figures a thread beside
the device takes 2.1 times what it takes in the CPU-only command.

Held at one load the factor is 1.2. Three runs in a row at power 19, files verified:

| run | load | us of wall a G1, G2 point (pool) | thread-us a G1, G2 product |
|---|---|---|---|
| Metal, pool of 8 (`RAYON_NUM_THREADS=8`) | 33 to 44 | 17.2, 33.4 | 116, 204 |
| CPU only, pool of 12 | 59 to 66 | 13.7, 24.0 | 164, 288 |
| Metal, pool of 12 | 65 to 67 | 22.5, 39.0 | 194, 354 |

So what halves the pool is the other work on this Mac, which also took the CPU-only
command from the survey's 28 s to 43.0, and what the command adds (20 threads on 12
cores, batches of 64 to 256 for 1,024) is about a fifth. The pool of 8 did as many G1
products as the pool of 12 (257,174 and 258,361 of 2,097,151) at 8.58 s against 10.85,
but at half the load, so it settles nothing. A quiet Mac has to say the rest.

## Sources

- Renes, Costello, Batina, "Complete addition formulas for prime order elliptic curves",
  eprint 2015/1060: algorithm 7, 12M + 2m3b + 19a; 8, 11M + 2m3b + 13a; 9, 6M + 2S +
  1m3b + 9a; remark 3.
- Explicit-Formulas Database, short Weierstrass `a = 0`, Jacobian
  (hyperelliptic.org/EFD/g1p/auto-shortw-jacobian-0.html): dbl-2009-l 2M + 5S,
  madd-2007-bl 7M + 4S, add-2007-bl 11M + 5S.
- libsecp256k1, `ecmult_impl.h` (`secp256k1_ecmult_odd_multiples_table`, the isomorphic
  curve `Y^2 = X^3 + 7 C^6`), `group_impl.h` (`secp256k1_ge_table_set_globalz`),
  `ecmult_const_impl.h` (groups of 5 bits, signed odd digits, a full-table scan).
- blst, `ec_mult.h`, `e1.c`, `e2.c`: window 5, Booth digits, Jacobian tables, GLV on G1
  and psi on G2, dbl-2009-l.
- Goundar, Joye, Miyaji, "Co-Z addition formulae and binary ladders", eprint 2010/309.
- Aranha, Karabina, Longa, Gebotys, Lopez, "Faster explicit formulas for computing
  pairings over ordinary curves", eprint 2010/526: an Fp2 product as 3 integer products
  and 2 reductions.
- 0xPolygonHermez/ptau-bls12-381-contribute v0.3.0, README and docs/DESIGN.md: its GPU
  loop is 255 doublings with an addition where the scalar's bit is 1, XYZZ, "not
  constant-time"; power 28 in 649 s on an RTX 5090 with an i9-14900K; the next challenge
  is a second pass there too.
- Apple GPU: 32 threads a SIMD group and up to 128 registers a thread
  (dougallj.github.io/applegpu/docs.html); threads fall off as a shader's registers rise
  (alyssarosenzweig.ca/blog/asahi-gpu-part-3.html). Metal Shading Language Specification,
  6.3: `mulhi`, `madhi`. Apple documents no number for a command buffer's time limit
  (`MTLCommandBufferError.Code.timeout`).
- iden3/powersoftau-bls12-381, README: the routes, 154.6 GB a file, ptau-native's times.

## Not measured

- Anything on a quiet Mac: the pool beside the device, the whole command's best time, the
  side stages apart from each other. The lock the two lanes shared went to the other
  lane's test suites for 70 minutes of the session, so the pool has one round, not three.
- A file larger than RAM. At power 28 the input is read once at 44 MB/s and the output
  written at the same rate, both far under the disk; the second pass reads 154.6 GB back
  that the page cache no longer holds, at the hash's 0.64 to 0.96 GB/s, which an internal
  disk does several times over and a slow external one might not. Writeback and the final
  sync of a 154.6 GB file were not timed.
- A run longer than 283 s: no drift there, and no 40-minute run.
- A squaring kernel, lazy reduction, and the Jacobian chains as a ladder: the chains are
  their operations in their order on curve points, with no result checked.
- Why 16,384 and 24,576 threads are slower a product than 12,288 and 32,768.
- Two queues, or two devices' worth of buffers at once: one queue runs one buffer at a
  time here.
- A dispatch over 100 ms in a real run: the probe's 113 ms G1 dispatch was left alone
  five times of five, a 271 ms G2 one was killed three times of three in one run and not
  in another.

## Commands

```sh
cargo build --release --locked --offline -p snarkrs --features metal
cargo build --release --locked --offline -p snarkrs-metal --example bls_secret_steps --example bls_secret_roof
cargo build --release --locked --offline -p snarkrs-ceremony --example bls_ceremony_trace
E=target/release/examples; B=target/release/snarkrs

# a round: one contribution with its calls, stages and buffers, then verify
G16_BLS_METAL_PROFILE=1 G16_METAL_CB_TIMES=1 $E/bls_secret_steps contribute in19.ptau out.ptau metal calls
$B powersoftau verify out.ptau
G16_BLS_CER_SECRET_THREADS=12288 [G16_BLS_METAL_SECRET_PHASES_G2=3] ...   # threads a buffer
G16_BLS_CER_SECRET_THREADS_G1=8192 G16_BLS_METAL_SECRET_CALL=16 ...       # lane 1: a group's own, MB a call
G16_BLS_CER_SECRET_THREADS_G1=65536 G16_BLS_METAL_SECRET_PHASES_G1=6 ...  # lane 2: a shape for every call
$E/bls_secret_steps contribute in19.ptau out.ptau none calls              # without the ladders

# the device
$E/bls_secret_roof counts
REPS=5 $E/bls_secret_roof field scan pressure jacobian
REPS=5 THREADS=4096,8192,12288,16384,24576,32768,49152,65536,98304 $E/bls_secret_roof ladder
GROUP=256 THREADS=8192,65536 $E/bls_secret_roof ladder
ONLY=g1 REPS=5 CUTS=1,3,5,6,8 THREADS=12288,49152,65536,98304 $E/bls_secret_roof cut   # lane 2
ONLY=g2 REPS=5 CUTS=2,3,6,10,14 THREADS=8192,12288,36864,49152 $E/bls_secret_roof cut

# beside the key scale; the pool's ladders
$E/bls_ceremony_trace sides in19.ptau 4 5
target/release/examples/bls_ladder 256 5 s1

# challenge contribute against contribute
$B powersoftau export challenge in19.ptau ch19
$B powersoftau contribute in19.ptau c.ptau --name=a -e=a --backend metal
$B powersoftau challenge contribute bls12381 ch19 rs19 -e=a --backend metal
$B powersoftau import response in19.ptau rs19 ir19.ptau -n=r && $B powersoftau verify ir19.ptau
```
