# backends

Scope: the implementation sections were checked against main `99288e84` (2026-12-21); each
evidence row names the run it records. Source support is not hardware validation.
Historical benchmark tables are not current conformance evidence.

## implementation

| backend | proving NTT | G1/G2 MSM | H storage | host bulk key retained | work modes | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | CPU | CPU | host | yes | variable, constant | native Rust |
| Metal | GPU | G1 GPU, G2 CPU (see below) | device | B-in-G2 bases only | variable, constant | Apple Metal, feature-gated |
| CUDA | GPU | GPU | device | no | variable, constant | NVIDIA CUDA/NVRTC, feature-gated |
| WGPU | GPU | GPU | device | no | variable, constant | native WGPU or browser WebGPU, feature-gated |

The GPU proving paths keep H resident between its computation and the H MSM. Debug
readback and host-H comparisons are separate from that normal path. A device H handle
belongs to the circuit that computed it, not another circuit or backend.

CUDA and Metal default to fusing H into the final store of C's forward NTT. CUDA keeps
both Montgomery and standard-form H buffers; Metal keeps only standard-form H. WGPU
defaults to standalone `h_join`, with a selectable fused epilogue. That default reflects
historical native Apple measurements, not a fresh benchmark or a browser performance
guarantee. Metal's normal H path submits gather and each of the three domain vectors in
separate sealed command buffers, not one command buffer for all stages. See the current
[CUDA](crates/cuda/src/stages.rs), [Metal](crates/metal/src/stages.rs) and
[WGPU](crates/wgpu/src/stages.rs) stage implementations.

`PreparedCircuit::key()` guarantees `n_vars`, `n_public`, `domain_size`, the full `vk`
(including `ic`), and `alpha_g1`, `beta_g1`, `beta_g2`, `delta_g1`, `delta_g2`. Dimensions
agree with the circuit accessors. Bulk coefficients and the five query vectors are
backend-dependent: Metal releases them after upload, except the B-in-G2 bases when that
MSM runs on the CPU.

Metal runs the B-in-G2 MSM on the CPU, on its own rayon pool sized like the global one,
while the GPU runs the other four MSMs. Variable work always does; constant work does
only when the key's finite G2 bases are at most 5/8 of the domain (a property of the key,
not the witness), and the CPU side then uses the CPU constant-work MSM.
`G16_METAL_G2_CPU=0` or `=1` forces the route. A witness that repeats values changes
the split, from a 2^17 domain up and never under constant work: the pool runs B in G2
grouped by witness value and, where that leaves it time, A and B in G1 the same way, the
GPU keeping the transforms, L and H. `G16_METAL_GROUP=0`, `=1` or `=2` forces none of
that, B in G2 alone or all three. On BLS12-381 Metal groups the witness MSMs by value on
the device and runs B in G2 on the CPU, grouped the same way. Retain or reload the
original key to prepare another backend; `key()` is not a re-preparation contract.

Variable work is the default. Constant work fixes scalar-dependent MSM sizing and
removes zero/one fast paths, but does not make GPU occupancy, contention or all other
witness-dependent work constant-time. CUDA constant work is opt-in via
`CudaBackend::constant_work()` or CLI `--constant-work` with the `cuda` feature. On
BLS12-381, constant work runs on the CPU, Metal, WGPU and CUDA
(`BlsCudaBackend::constant_work()`).

| ceremony seam | CPU | Metal | CUDA | WGPU |
| --- | --- | --- | --- | --- |
| MSM (`setup`, `zkey verify r1cs`) | supported | supported | supported | unsupported |
| group FFT (`ptau prepare`) | supported | supported | supported | unsupported |
| key scaling (contribute/beacon) | supported | supported | BLS12-381 only | unsupported |

These are capability boundaries, not a promise that every ceremony command uses a GPU.
Unsupported CLI selections fail before input/output work or entropy prompts rather than
silently substituting CPU. Supported accelerators still require their build feature and
runtime. See the [selection gates](crates/lib/src/backend.rs) and
[prepared-circuit contract](crates/groth16/src/lib.rs).

On BLS12-381 the key scale of a contribution (`powersoftau contribute`, `challenge
contribute`, `zkey contribute`, `bellman contribute`), whose scalars are the toxic waste,
runs constant time on the CPU, Metal and CUDA. The GPU kernels (`bls_sec_mul_*`) are the
CPU's ladder a thread: a fixed-length split on the host, every digit odd and nonzero, each
table entry out of a masked scan of all eight, complete addition formulas, so a thread's
instructions, loads and stores follow its position and not the scalar, and a submission's
dispatch count, thread count and buffer sizes follow its point count alone. On Metal the
CPU's ladders and the device take a call's points from its two ends until they meet, so
which side a point lands on follows how fast each ran, never a scalar. Beacons, whose key is
public, keep the faster variable-time kernels. The kernels were audited through stand-ins
([`security/ct-audit/gpu.sh`](security/README.md#instruction-level-audit-of-the-constant-time-paths)):
the Metal source compiled as C++ by clang and the CUDA unit by clang's NVPTX back end, a
taint pass over the IR from the scalar words finding no secret branch or index. What Apple's
Metal compiler, NVRTC and the drivers emit was not read. See the
[Metal](crates/metal/src/bls12_381/ceremony/secret.rs) and
[CUDA](crates/cuda/src/bls12_381/ceremony/secret.rs) key scales.

The Metal BLS12-381 ceremony reads a few tuning variables. `G16_BLS_CER_BUDGET` (8192) is
the G1 products a command buffer of the public kernels holds, a G2 product counting two:
a beacon's key scale, the other multiplications and the group FFT's passes. A piece of
more products than that, up to eight budgets, is cut in time: every product of it in each
command buffer, for a run of its windows.
`G16_BLS_CER_SECRET_THREADS`, or `_G1` and `_G2` for one group, is the threads a command
buffer of the secret key scale holds, and `G16_BLS_METAL_SECRET_PHASES_G1` and `_G2` cut a
secret ladder into that many dispatches. With none of them set a buffer is 8192 threads and
G2's ladder two dispatches, until the device's own clock has shown that it runs buffers of
12288 threads, G2's ladder in three dispatches, in under 30 ms and faster a product, which an
M2 Max does; a device that does not keeps the first shape.
`G16_BLS_METAL_SECRET_CALL` (64) is the megabytes of points a phase 1 contribution brings a
call, which it holds three times over; `G16_BLS_METAL_SECRET_CPU_SHARE_G1` and
`_G2` fix the permille of a secret call's points the CPU's ladders take, which a call
otherwise sets from its measured rates; `G16_BLS_METAL_CPU_SHARE_G1` and `_G2` do the same
for a public call, a beacon's key scale or a batch of setup's slot sums.
`G16_BLS_METAL_PROFILE` prints each call's time and, for a secret one, its stages on stderr. A contribution checks the next batch of points while the key scale runs
on this one, on a side pool of up to four threads, so the device does not wait on it.
`G16_BLS_METAL_MIN_POINTS` (256) is the fewest points or terms a call brings the device,
and `G16_BLS_METAL_HOST_THREADS` (4) the threads of the device side's host work.

On BLS12-381, `powersoftau prepare phase2` on Metal runs the four sections off one queue of
blocks, the device and the pool each on the group it is better at by the two rates: the
device takes G1 from the largest block of every section, the pool takes G2 from the
smallest and the blocks under `G16_BLS_METAL_FFT_MIN_BLOCK` (1024), and out of its own
group a side takes one of the other's only when it would be done with it before the other
side is with all that is left there, by `G16_BLS_METAL_FFT_CPU_RATE_G1` and `_G2` (430 and
1100, the pool's rate against the device's, permille). The blocks are held until all are
done and written in the file's order, so the four sections' points are in RAM at once (593
MB at power 17, 19 GB at 22): a file whose sections would not fit `G16_CEREMONY_MEM` that
way, or one with a point outside the subgroup, goes a section after another, as every file
does on the CPU and on CUDA. A pass on the device goes a piece of 2^16 G1 or 2^15 G2
butterflies at a time, cut in time as above.

On BN254 a contribution's key scale runs constant time on the CPU and on Metal; CUDA has
no BN254 key scale. Metal's kernels (`cer_sec_mul_*`) are the CPU's BN254 ladder a thread,
built as the BLS12-381 ones are: the split along the endomorphisms on the host in
fixed-length arithmetic (two halves on G1, four parts along `phi` and `psi` on G2, a
part's sign a mask), every digit odd and nonzero, each table entry out of a masked scan of
all eight, `msm.metal`'s complete formulas, and a dispatch whose shape follows the point
count alone. The CPU's ladders and the device take a call's points from its two ends by the
two sides' clocks, as above. The kernel a beacon keeps follows its scalar, which is why
contributions ran on the CPU alone between `cbe46892` and this one; `gpu.sh` runs the same
taint pass over this source and finds no secret branch or index. See the
[BN254 key scale](crates/metal/src/ceremony/secret.rs). Its variables:
`G16_METAL_SECRET_THREADS_G1` and `_G2` (24576 and 8192) are the threads a command buffer
holds, `G16_METAL_SECRET_PHASES_G1` and `_G2` (1 and 2) the dispatches a ladder is cut
into, `G16_METAL_SECRET_CPU_SHARE_G1` and `_G2` fix the permille of a call's points the
CPU's ladders take, `G16_METAL_SECRET_MIN` (2048) is the fewest points a call brings the
device, `G16_METAL_SECRET_WORKERS` (3) the threads that keep a piece each on it, and
`G16_METAL_SECRET_PROFILE` prints each call's split and time on stderr.

On BN254, `groth16 setup` and `zkey verify r1cs` on Metal run a section's ladders on the
device beside the pool's: the pool takes the section's tasks from the front and four threads
take them from the back for the device, a product a term, until the two meet, the device's
part what the two rates so far leave it. Both read public data, the circuit's coefficients
and a ptau's points. `G16_METAL_PRODUCTS_G1` and `_G2` (49152 and 12288) are the products a
command buffer holds, and `G16_METAL_PRODUCTS=0` leaves every ladder to the pool. The
kernels compile on a thread of their own, a few seconds on a binary's first run and
milliseconds from the shader cache after: until they are ready the pool composes alone, and
the command waits for a compile it started before it exits, so the next run has them.

On BN254, `powersoftau prepare phase2` on Metal runs the four sections off one queue of
blocks, the device and the pool each on the group it is better at: the device takes G1 from
the largest block, a size across the three sections at a time and from 2^15 down all that
is left, the pool takes tau in G2 from its largest block and the blocks under
`G16_METAL_FFT_MIN_BLOCK` (4096), and out of its own group a side takes the other's only
when it would be done first by `G16_METAL_FFT_CPU_RATE_G1` and `_G2` (270 and 720, the
pool's rate against the device's, permille). With either at 0, and on a file whose four
sections would not fit `G16_CEREMONY_MEM` at once, the sections go one after another, the
device on every block from the crossover. A batch of a pass on the device is
`G16_METAL_FFT_BUDGET_G1` and `_G2` threads wide (131072 and 32768) and is cut in time into
command buffers of `G16_METAL_FFT_CUT_MS` (20) of ladders.

A beacon's key scale on BN254, phase 1's and a zkey's, shares a call's points the same way
and without a clock: the pool's ladders take batches from the front and four threads take
pieces of 24,576 G1 or 6,144 G2 points from the back for the device, half of what is left
at most. `G16_METAL_KEY_WHOLE=1` sends a call whole to the device, and
`G16_METAL_KEY_PROFILE` prints each call's split and time on stderr.

## what `auto` picks

`--backend auto` picks between the backends of the tables above for speed alone: they all
write the same ceremony bytes and proofs that verify. An explicit `--backend` always wins, and
nothing defaults to `auto` but the Node package's `Prover.load`. The code is
[`auto.rs`](crates/lib/src/auto.rs) and [`profile.rs`](crates/lib/src/profile.rs) of `snarkrs-lib`.

`snarkrs speed` leaves its fitted seconds a command, curve and backend, and how sure they are,
in `~/.cache/snarkrs-speed/profile.json` (under `XDG_CACHE_HOME` where that is set;
`SNARKRS_SPEED_PROFILE=FILE` moves it, `=0` neither reads nor writes one, `--no-save` writes
none; off Unix there is none). `auto` uses it when the snarkrs version, the backends compiled
in, the architecture, the CPU model, the GPUs and the thread count are the ones it was made
with, and the file is a regular one of this user's that nobody else can write. Anything else is
ignored with a `-v` line. At the command's own size, a backend ahead by more than a tenth
however far off the runs may be is taken; closer or rougher than that, the fixed rule decides. An
entry that is sure is not replaced by one that is rough, was given fewer `--seconds` or
compares fewer backends.

| command | its size | without a profile: Metal from (macOS 14 on) | CUDA |
| --- | --- | --- | --- |
| `powersoftau contribute`, `challenge contribute` | the power | BN254 2^14, BLS12-381 any | BLS12-381 any |
| `powersoftau beacon` | the power; not in a profile | BN254 2^15, BLS12-381 any | BLS12-381 any |
| `powersoftau prepare phase2` | the power | 2^11 | BLS12-381 any |
| `powersoftau convert` | the power; not in a profile | 2^12 | BLS12-381 any |
| `groth16 setup`, `zkey verify r1cs` | the circuit's scalar multiplications | BN254 2^16, BLS12-381 2^13 | no |
| `zkey contribute`, `bellman contribute` | the domain | BN254 2^15, BLS12-381 any | BLS12-381 any |
| `zkey beacon` | the domain; not in a profile | BN254 2^15, BLS12-381 any | BLS12-381 any |
| `groth16 prove`, `fullprove` | the domain and the witness entries other than 0 and 1 | BN254 2^18 of the two, BLS12-381 a 2^15 domain | by points a thread |
| `Prover.load` of the Node package | the domain | BN254 2^15, BLS12-381 a 2^15 domain | by points a thread |

A contribution goes only to a backend whose key scale is constant time: the CPU and Metal on
both curves and CUDA on BLS12-381, whatever a profile says. `--constant-work` is not what
`speed` runs, so its proofs go by the fixed rules, which are CUDA's on BN254 and the CPU
otherwise. A fixed rule never names WGPU; a profile that measured it well ahead can, for a proof.
A GPU that does not open is a warning and the CPU. The Metal thresholds are from one M2 Max, the
CUDA ones from a T4; the measurements are beside them in the source.

## failure policies

Checked `prove` verifies its proof before returning it. Backend-internal submission
retries are distinct from CLI proof retries: Metal and native WGPU retry eligible
interrupted submissions, without switching to CPU. CUDA retries no driver call and does not
rebuild its context: a kernel exception poisons the context for the rest of the process, and
its device fault says so. Library proving and browser WebGPU proving do not automatically
fall back to CPU.

The CLI defaults to self-verification and fallback. After a GPU self-verification failure
or device fault it retries the proof once on that backend, then reloads the key for a
checked CPU proof. The CPU factory must identify as CPU and match dimensions, full VK/IC
and the five assembly headers. Deterministic input errors do not trigger this policy;
CPU preparation or proving errors propagate, not success. Timings name the successful
backend. `--fallback=false` disables CLI fallback; `--self-verify=false` bypasses checked
proving and disables that fallback policy. See the [policy](crates/lib/src/fallback.rs).

WGPU `Auto` is limit negotiation, not CPU backend selection. It raises buffer and
storage-binding capacity while keeping Floor kernel geometry; a refused Auto device
request can retry with Floor limits on WebGPU and records the reason. Chunked base
bindings are implemented, but other buffers, bindings and total memory still bound
capacity. A capacity refusal is not a proof-success result.

Accelerated ceremony outputs use a reserved sibling stage and publish by rename only
after the operation completes. Errors leave the destination unchanged; cleanup is best
effort. The [writer contract](crates/ceremony/src/write.rs) assumes a trusted output
directory, not adversarial path replacement. The stage is fsynced before the rename and,
on Unix, its directory after it (`46bd1a9`); on macOS that is plain `fsync(2)` (`1bac74c`),
which does not flush the drive cache. Validated Unix/APFS behavior is atomic visibility,
not crash durability, universal filesystem alias handling, or arithmetic verification.
Low-level `BinFileWriter::create` still truncates directly.
Metal's sealed ceremony/group-FFT submissions detect incomplete execution. A matching
completion token does not detect completed but wrong arithmetic.

## evidence

CURRENT means implemented in this source. EXECUTED means the named run passed within
its stated scope. COMPILE means build coverage only. BLOCKED/NOT RUN and UNSUPPORTED
are not passes. The runs below are recorded evidence, not new runs performed for this
documentation change. Commands and detailed F evidence live in
[test-support/README.md](test-support/README.md#required-cli-conformance-stage4-par-f).

| status | scope | evidence and limits |
| --- | --- | --- |
| EXECUTED, coordinator F reruns on `2348fb0` | CPU variable/constant; Metal variable/constant on Apple M2 Max; WGPU Floor and Auto variable/constant on Apple M2 Max IntegratedGpu, Metal transport | 9 guards passed. The 2 proof gates are ignored by default, but explicit selection passed all 8 jobs, 16/16 fixture cases. |
| EXECUTED, F agent before review | capacity and negative selection checks | 3 CPU capacity tests and exact Floor `2^23` pre-allocation refusal passed; 5 negative process probes failed nonzero with `UNAVAILABLE`. These are not coordinator reruns or large proof passes. |
| COMPILE, F | CPU/CUDA integration targets; default plus Metal/WGPU targets | release/locked/offline builds passed; CUDA had no current physical run. |
| EXECUTED, Stage3 | 5 fallback tests, 56 web tests; desktop Floor Chrome 154 smoke, both work modes | 14 selftests and 4 snarkjs-accepted GPU proofs passed. Browser scope is bounded tiny-circuit validation, not phones or production assets. |
| EXECUTED, C3 `621a9e0` | Metal sealed ceremony/group FFT | 68 tests passed, 1 measurement ignored. Synthetic fault recovery and CPU comparisons, not a production arithmetic guard or BUG-28 real-load closure. |
| EXECUTED, main `d506763` | domain `2^22` same-instance large proof gate, variable work: CPU, Metal, WGPU Floor/Auto | 4/4 jobs passed, each `1/1` on `large/js_384x384_d32`, totaling 4 large cases; both verifiers and reference public signals accepted, no fallback. Large constant work and domains above `2^22` remain unexecuted. |
| EXECUTED, CUDA `c50353c`, merged on `b759c4c` | Tesla T4, driver 595.91.07, NVRTC 12.8.93; variable and constant proving | 5 mandatory device tests passed; CPU H/all-five-MSM/pinned-proof comparisons for tiny_mul and sha256 passed. 4 no-fallback CLI proofs accepted by snarkjs with reference public signals. 20 serial warm reps verified. Other NVIDIA devices and large CUDA proofs untested. |
| CURRENT, historical only | CUDA ceremony group FFT | source support and historical benchmarks, not a fresh ceremony run. |
| EXECUTED, BLS12-381 on a T4, `a40f4bf2`, `11854791`, `8d2b845a`, `0c4026d5` | CUDA ceremony MSM and group FFT on BLS12-381 (`groth16 setup`, `zkey verify r1cs`, `ptau prepare phase2`, convert) | setup and verify run on cuda against cpu through `cuda-bls-guest.sh --cer-ab` (`8698d1d2`, outputs compared with `cmp`), a tie in time at 2^16; the `bls12_381_cuda` tests hold the multiexp and group FFT to the CPU's; prepare phase2 at 2^20 in 414 s. |
| COMPILE only | CUDA ceremony MSM on BN254 (`groth16 setup`, `zkey verify r1cs`) | cross-built for Linux x86-64; its device tests and the setup and verify end to end in `cuda-gate-guest.sh --ceremony-only` (`2f4b8b5a`) have not run on a T4. |
| EXECUTED, `eb5bb6a8`, `28ae0639` | BLS12-381 browser proving: Safari 27.2 on Apple M2 Max; Safari on an iPhone 17 Pro (iOS 26.3) and an iPhone 16 Pro (iOS 26.0) | traces equal native's on tiny_mul to js_16x16_d32 (Safari, 829-909 ms; 17 Pro, 9.7 s at the 1 M iOS submission cut of `deda2b5f`) and tiny_mul to js_8x8_d32 on the 16 Pro (7.7 s, snarkjs 0.7.6 verified every proof, after the probe kernel fix `3d42a38f`). |
| BLOCKED | BN254 on phones and Safari, other browser/device combinations | BN254's phone runs are the September sweeps (`4238eecc`, `d4191c7d`), not repeated; nothing else is validated beyond the desktop smoke or shader compilation. |

Each corrected F case covered `tiny_mul` (domain 8) or SHA-256 (domain 65536): CPU H and
all five MSM comparisons, exact GPU Device-H backend tag (CPU Host-H), resident versus
host-H, zero/nonzero pinned proofs accepted by both our verifier and snarkjs, and repeat
proving. Tiny also had independent H/MSM vectors, malformed-key and concurrent proving
checks against sequential CPU references. SHA had a CPU stage oracle and independent
proof verification, not an independent stage oracle. These are direct-API/JSON
interoperability checks, not CLI argument-dispatch proof coverage.

F Floor requested/granted buffer and storage-binding limits were 268435456/134217728
bytes. Auto requested/granted 4294967295/4294967292 bytes without fallback. Both kept
16 KiB workgroup storage and 256 invocations. This is bounded proof and negotiation
evidence, not universal capacity.

The later large run used unchanged tracked source at `d506763`, domain 4194304, on the
same inspected backend instance without fallback. Metal reported Apple M2 Max; WGPU
reported Apple M2 Max IntegratedGpu with Metal transport. Floor requested/granted
268435456/134217728 buffer/storage-binding bytes; Auto requested/granted
4294967295/4294967292 without fallback. Both kept 16384 workgroup bytes and 256
invocations. Our verifier accepted each serialized proof against the fixture vkey;
snarkjs accepted it and public signals matched the reference. Four proof/public pairs
were retained and their sizes, JSON and SHA-256 hashes checked.

Large evidence is retained at repository-root `target/large-validation-main/summary.json`
and `target/large-validation-main/handoff.json`, with per-job logs and proof/public JSON
under that directory (local, ignored, not published). The original F worktree evidence
was removed by automatic cleanup; it is not a retained evidence path. These four large
cases are separate from the bounded eight jobs and sixteen cases above. Normal memory
pressure was observed. Elapsed times include builds; sampled aggregate process RSS is
not physical footprint. This validation is not a benchmark or speed comparison, or CLI
argument-dispatch coverage. See the [large-run evidence](test-support/README.md#large-main-execution-evidence-d506763).

Stage3's local smoke evidence is `target/parity-browser/stage3-coordinator-smoke/evidence.json`
(ignored, not published). Rust wasm source revision `d16e568` and supplied-byte SHA-256
`aa141e9c237d276c3dc5984d09f02d38286aaa179fd2e6dd474ae3921c3c04a3` identify caller-declared,
pre-wasm-opt release assets. The run substituted a tiny catalogue/configuration. Adapter
identity came from a separately requested window adapter, not worker-device attestation;
see the [smoke harness](web/scripts/browser-parity.mjs).

CUDA evidence is retained at repository-root `target/cuda-validation-20261009/summary.json`,
with gate logs, CLI proof/public JSON, snarkjs logs and warm CSVs (local, ignored).
Five warm reps per fixture/mode measured medians of 2.379/22.991 ms on tiny_mul and
17.782/83.659 ms on sha256 (variable/constant). This bounded T4 sample is not a speed
claim for other circuits or GPUs. After the CLI relocation, main `e338b8f` rebuilt
successfully and repeated four no-fallback CUDA CLI proofs on the same T4; snarkjs
accepted all four and public signals matched. Four selection guards and three CPU
CLI regressions passed on that main. See the [CUDA gate scope](test-support/README.md#nvidia-constant-work-execution-2026-10-09).

This evidence does not establish full backend parity. Other NVIDIA devices, large CUDA
proofs, phones, large constant-work runs, domains above `2^22` and a production
wrong-arithmetic guard remain open. Default
full CPU duplication has not been approved for its cost; sealed completion and synthetic
recovery do not replace it.
