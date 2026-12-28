# Security and hardening report

Four audits and three adversarial test suites, run against the tree at commit `e04b9af`
on an Apple M2 Max, macOS 26.6. Raw notes are in `security/notes/`: four `audit-*.md`
files (our code) and four `research-*.md` files (prior art, CVEs, and the theory the
audits are measured against). The test suites are
`bin/snarkrs/tests/{campaign,verifier_negative,edge_witness}.rs`.

Nothing in this report is a fix. The audits were report-only and the test lanes added
test files only. The findings below are as audited, and their file and line references are
to that tree; the table that follows says what has landed since. The production audit of
2026-12-21 has its own section after that table.

## Status as of 2026-12-21

| # | Finding | Status |
|---|---|---|
| 1 | Hostile zkey zeroes the blinding | Fixed, `3b1333e` |
| 2, 17 | `domainSize` allocation bomb, no two-adicity bound | Fixed, `3b1333e` |
| 3 | Query sections never validated | Fixed, `9445d85`: every point on the curve at load; the G2 subgroup is checked on the proof's `B` (`d170f78`, `3a610a5`) because per point it costs 1.2-6.6 s. `load_unchecked` skips it |
| 4 | Metal command buffer status never checked | Fixed, `69d2802` (`cb::wait_ok`) |
| 5 | Threadgroup memory never cleared | Fixed, `dd21174` |
| 6 | Witness-dependent MSM cost | CPU: opt-in constant work, `ae15a9b` (`prove --constant-work`; +2.9% dense, 2.2-3.9x bit-heavy); stage 0 multiplies every nonzero of A and B by its witness value with no zero or one shortcut, and the MSMs send every base not at infinity through the bucket loop, a zero digit into a dummy bucket, which costs more than a nonzero digit's batched fill: a sparse witness is 21% slower on a 2^16-point G1 MSM (2026-12-21 audit, arith-cpu-2). Not constant time. Metal: opt-in constant work, `f48db69`, `3bd3aec`, `6c026ce`, `c233628`, `12726e0` (`--backend metal`; keccak256 4.2x variable, anon-aadhaar about 2.7x); stage 0, the accumulation, the merge and the reduce follow the key: every data-dependent choice in the accumulation and fold is a select, every addition a complete formula, one store per entry (flat to rep noise across zeros, ones, bits, dense, one-value and small witnesses at 2^18, `constant_work_phase_flatness`); the digit pipeline's atomics (0.54 to 1.90 ms at 2^18 across those witnesses) and the cache lines stores land on still follow occupancy. Not constant time. wgpu: opt-in constant work, `095a3d1`, `4f41e6d` (`--backend wgpu`, and `prove(true)` in the browser; keccak256 5.2x variable, anon-aadhaar 2.9x); stage 0, the accumulation, the merge and the reduce follow the key as on Metal (flat to rep noise across the same witnesses at 2^18), except that each store branches on which buffer it goes to, because WGSL cannot select between pointers into two buffers (both arms store the same bytes); the digit pipeline's atomics (0.74 to 1.96 ms at 2^18) and the cache lines stores land on still follow occupancy. Not constant time; not yet run on an iPhone. cuda: opt-in constant work, `a61f650` / `c50353c` / `c7f5dcc` / `f464764` (`--backend cuda`; keccak256 417 ms against 52 variable on a Tesla T4, anon-aadhaar 1.98 s against 0.41); the accumulation adds each affine base with the complete mixed formula (RCB Algorithm 8) and keeps the accumulator by select for a base at infinity or a padded iteration, the fold and reduce use the projective complete formula, one store per entry; G2 phases flat to 1.8% and G1 to 4% across the same witnesses at 2^18; the digit pipeline's atomics (1.3 to 2.5 ms) and the addresses loads and stores touch still follow occupancy. An earlier probe (`c7f5dcc`) saw the G1 accumulation move from 36 to 51 ms at 2^18 with sort order on a T4; the `f464764` probe did not reproduce it and the cause is not established. Not constant time; see [bounded evidence](../BACKENDS.md#evidence). |
| 6 | Witness-dependent MSM cost on BLS12-381 | CPU: opt-in constant work, `0a7b824`, `0aacf11`, `e1fd81d` (`prove --constant-work` on a BLS12-381 key; js_2x2_d16 to js_16x16_d32, whose witnesses are 1.8-2.8% zeros and ones, level with variable within the noise of a load of 80-130 on the M2 Max; on a 2^16-point G1 MSM at a load of 6.5 a sparse witness is 34% slower than a dense one, 2026-12-21 audit, arith-cpu-7); stage 0 multiplies every nonzero of A and B by its witness value with no zero or one shortcut, and the MSMs send both GLV halves of every scalar whose base is not at infinity through the bucket loop, a zero half included, a zero digit into a dummy XYZZ bucket, so the entry count, window width and additions follow the key (`constant_work_ignores_the_scalar_values_g1`/`_g2`, `constant_work_gather_matches_and_multiplies_every_term`, trace equal to the variable backend's on zeros, ones, bits, one-value and dense witnesses). The batched fill's conflict rounds, the order of bucket hits and the GLV split's final correction still follow the scalars. Not constant time. Metal: opt-in constant work, `da284b0`, `651bad4`, `eee3773` (`--backend metal --constant-work` on a BLS12-381 key; on the M2 Max at a load of 86-90, medians of 6 and 10 interleaved rounds of 3: js_2x2_d16 110-113 ms against 123 variable, js_8x8_d32 297-323 against 216-227, js_16x16_d32 502-547 against 339-366, where BN254's Metal constant work reads 59-60, 117-132 and 188-199); BN254's Metal constant work on this curve: the gather multiplies every term, the witness is neither classified nor grouped by value, A, B-in-G1, L, H and the GPU's B-in-G2 share are dense 255-bit plans whose zero digits go to 64 dummy rows a window, and the accumulation, the fold tree and the reduce decide by select and add with the complete projective formulas (`emit::complete`), so every proof submits the same command buffers and dispatches the same kernels on zeros, ones, bits, one-value and dense witnesses (`constant_work_dispatches_the_same_on_every_witness`), plans take the same buffers on every scalar pattern (`constant_work_geometry_ignores_the_scalars`) and the trace equals the CPU's on all of them; the CPU's B-in-G2 share runs under `Work::Constant` and is not steered. The digit pipeline's atomics, the addresses the accumulation's and fold's stores land on, and the host combine's identity tests still follow the witness; per-phase flatness is not yet measured. Not constant time. wgpu: opt-in constant work, `0b4bff0`, `b956e50` (`--backend wgpu --constant-work`, `BlsWgpuProver::constant_work`; in the browser package `bls_prepare(true)` and `bls_prove(true)`, the page's constant-work control on a BLS12-381 key, with traces equal native's in Chrome 158 and Safari 27.2 on js_2x2_d16 to js_16x16_d32); stage 0 multiplies every term, every MSM plans from the key (every scalar counted 255 bits), every scalar has an entry in every window with a zero digit a mixed addition into its window's dummy bucket, and every spill slot and every bucket of the reduction costs an addition, empty ones the identity; B in G2 stays on the device, since on the CPU pool `snarkrs_msm`'s constant fill took js_16x16_d32 to 580-837 ms, the zero-heavy witnesses slowest. js_16x16_d32 `h_and_msms` 520-631 ms across the real, zeros, ones, bits, one-value and dense witnesses (variable 226-641), js_8x8_d32 298-379 (variable 190-429), M2 Max at load 54-61, the zero-heavy witnesses the fast end; plans equal across all six, traces equal `bls-cpu`'s (`bls12_381_constant_work.rs`). The sort's atomics, where each entry lands (which runs a slice holds, which stores spill) and the XYZZ addition's identity and doubling tails, an empty bucket's identity among them, still follow the scalars. Not constant time. CUDA: opt-in constant work, `efdff20`, `fbd61ce` (`--backend cuda --constant-work` on a BLS12-381 key, `BlsCudaBackend::constant_work`); the Metal design in CUDA: the gather multiplies every term, the witness is neither classified nor grouped by value, A, B-in-G1, L, H and the GPU's B-in-G2 share are dense 255-bit plans whose zero digits go to 64 dummy rows a window, and the accumulation, the fold tree and the reduce decide by select and add with the complete projective formulas, compiled into a unit of their own; the CPU's B-in-G2 share runs under `Work::Constant` and is not steered (all of B in G2 is on the GPU by default). On a T4 (g4dn.xlarge), traces equal `bls-cpu`'s on every artifact for the real, zeros, ones, bits, one-value and dense witnesses at G2 shares 0, 333 and 1000, every witness makes the same MSM launches, threads and readbacks, and the CLI's proofs verify in snarkjs 0.7.6. Medians of 6 interleaved rounds of 3 across those six witnesses: js_2x2_d16 48.1-52.1 ms against 6.1-35.5 variable, js_8x8_d32 209-216 against 30-139, js_16x16_d32 361-373 against 57-230, so constant work moves 3% where the variable path moves 4x, and costs 1.5-1.6x on the dense witness and 1.5-2.7x on the real one (js_2x2_d16 to js_16x16_d32). The digit pipeline's atomics, the addresses the accumulation's and fold's stores land on, and the host combine's identity tests still follow the witness. Not constant time. |
| 7 | GPU concurrency failure | Fixed on Metal, `2e2d06f`, and on wgpu, `4ce2c96`, where wgpu hid the kill and proofs came back wrong: macOS `ImpactingInteractivity` kills of a proving command buffer, now retried whole. One unchecked proof came back wrong after a GPU hang and recovery under deliberate three-process overload: **open**, caught by `prove`'s self-verify |
| 8 | Lenient proof JSON encoding | Fixed, `d170f78` |
| 9 | `verify()` validates nothing | Fixed, `d170f78`; `verify_unchecked` is the bare check |
| 10 | Section 4 read twice, second pass unchecked | Fixed, `9445d85` |
| 11 | Coordinates never range-checked | Fixed, `77230e1` |
| 12 | SIGBUS on concurrent truncation | Accepted risk |
| 13 | `n_public` trusted from the key | Fixed, `ded32c4` (`prove --vkey`; an all-public key is refused without it) |
| 14 | Metal pools keep the previous witness | Fixed on Metal, `dd21174`. CUDA kept the witness in pooled device memory until `003f3280` and wgpu in its pooled staging until `25eaf7c0` (2026-12-21 audit, cuda-gpulayout-6, wgpu-web-2) |
| 15 | Bucket-clear couplings | Fixed, `dd21174` |
| 16 | Exceptional additions untested | Fixed, `dd21174` |
| 18, 19 | Section-count reservation, 32-bit arithmetic | Accepted risk |
| 20 | Section 10 never read | Accepted risk; `snarkrs zkey verify` is the non-circular check |
| 21, 22 | Infinity in a proof, degenerate key | Fixed, `d170f78` |
| 23 | Empty IC panics | Fixed, `b46c3e8` |
| 24 | `multi_pairing` unwraps | Fixed, `b48d1b7` |
| 25 | No memory hygiene | Fixed where it can be on the CPU and Metal, `159c672`: scrubbed witness images, no core file from `prove`; the CPU's NTT scratch (`b56b776`, `e6bbdd0`, `be590f3`) and MSM scratch (`0e580d9`) zeroed before it is reused or freed, except the scalar BLS12-381 fill's in `crates/field`. No core file from any command since `c3ee7516`; CUDA's witness and key split as finding 14, `003f3280`, `de58591b` (cuda-gpulayout-3, -6) |
| 26 | `prove_with_blinders` public | Fixed, `6841752`: behind a dev-only feature; `assemble` draws its own blinders |
| 27 | Metal fragility items | Fixed, `dd21174` |
| 28 | In-process witness not checked | Fixed, `3a610a5` |
| 29 | Shifted query sections leak through `C` | Found since; see below. Closed on every checked path, `3a610a5` |
| 30 | Browser prove returned unchecked proofs | Found since. Fixed, `3a610a5`, `6841752` |
| 31 | Key with no phase-2 contribution accepted | Found since. Fixed, `9445d85` |
| 32 | wgpu floor profile cannot hold anon-aadhaar's G2 bases | Found since. Fixed, `f8a06eb` (U15): CSR, bases and MSM scratch are cut into pieces that fit; 2^23 is the next frontier |
| 33 | Verifier exports accepted a key with no phase-2 contribution | Found since (December audit). Fixed, `7d61f90` |
| 34 | Trace exports shipped in the browser package | Found since (December audit). Fixed, `b8a928a` |
| 35 | Ad-hoc OS entropy; ceremony RNG and blinders not zeroized | Found since (December audit). Fixed, `8146657` |
| 36 | Contribute scaled by the secret in variable time | Found since. Fixed: BLS12-381 CPU `241dece`, Metal `ada48ac`, CUDA `61dffbc`; BN254 `cbe4689`, on AVX-512 IFMA lanes `df19963`; the last single-point products and `1/delta` `a3f7081`; see below for what still follows the secret, and findings 39 and 40 for what the compiled CPU code did until `2836978` and `339c5b0` |
| 37 | Contribute multiplied unchecked input points by the secret | Found since. Fixed, `84d9510`: every contribute command refuses a point off the curve or outside the subgroup before the secret meets it |
| 38 | BLS12-381 `zkey verify` accepted L or H points outside the subgroup | Found since. Fixed, `ffd930b`: sections 8 and 9 of the final key are checked once before their sums; BN254 gains an explicit on-curve test |
| 39 | The CPU ladders' table lookup compiled to a branch on the secret digit | Found since (instruction-level audit of `589e4aad`). Fixed, `2836978`: `select`'s mask goes through `black_box`; no secret branch left in the rebuilt binary on either target; 3.4 to 5.9% on the scalar ladders, nothing where the IFMA ladders run |
| 40 | The IFMA ladder branched on a 52-bit prefilter of its denominators | Found since (same audit). Fixed, `339c5b0`: the exit test is a full compare kept as a mask every round; 1.5 to 2.5% on BLS12-381 contribute with AVX-512 IFMA |

## Production audit, 2026-12-21

Run against `c0359c2a` and `44d91468`, one commit later. A research pass over published ZK
prover and ceremony bugs gave a 29-item checklist and 13 leads into this tree. Eleven lanes
then read the code in parallel (formats and inputs, Groth16 soundness, CPU arithmetic,
ceremony phase 1, ceremony phase 2 and setup, Metal, CUDA and GPU layout, wgpu and the
browser, gnark and the witness, CLI and supply chain, side channels and secrets), posted to a
shared board and hunted their own area for the classes the others found. Every finding at
medium or above went to two independent skeptic verifiers, who tried to refute it, re-ran or
re-read its proof of concept and set the final severity; low and info findings were not
verified. No finding was refuted, and nothing breaks soundness on an honestly made key. Not
covered: no CUDA device (that lane is static), no GPU or browser proof of concept, compiled
Metal and NVIDIA code unread, the constant-time scan on aarch64-apple-darwin and
x86_64-linux only, no format fuzzing. Since then the scan covers all four release targets
(below) and the format readers have a fuzz harness, `a3df00d1`: 14 cargo-fuzz targets
(ptau and its verify, zkey, r1cs, wtns, gnark's VK, proof, witness and proving key,
proof.json, public.json, vkey.json, input.json through the wasm calculator, and bellman
mpcparams, each on both curves), 300 s a target on 2026-12-22, about 70 minutes and 8.7
million inputs in all, with no crash, panic, OOM or timeout (`fuzz/README.md`, `1fc809b2`).
`bellman`, `ptau_verify` and `gnark_pk` ran at 47 to 168 inputs a second and want hours.

Verified:

| ID | Finding | Severity | Status |
|---|---|---|---|
| cli-supply-chain-2 | wasmtime 34.0.2 carried two Cranelift sandbox escapes (RUSTSEC-2026-0379, -0380) a hostile `circuit.wasm` reaches | High | Fixed, `e61f7eac` (wasmtime 36.0.25); CI fails on any RustSec advisory in `Cargo.lock`, `0721f9f0`; serde_json past three advisories, `15313696`; yanked serde and pin-project-lite moved, `4cbbdb0e` |
| ceremony-phase1-7 | BLS12-381 prepared ptau verify passed an order-3 point about 1 run in 3, and setup copied it into the key's H | Medium | Fixed, `b93e29f0`: verify checks every point of sections 2 to 5 and 12 to 15 on the curve and in the subgroup, both curves; `fb1c2a56`: setup checks every ptau point it puts in a key, the H block included. Cost on a quiet M2 Max at 2^20: `powersoftau verify` 1.56 to 2.30 s on an unprepared BN254 file (+47%), 4.14 to 5.96 s on BLS12-381 (+44%), 15.68 to 17.49 s on a prepared BLS12-381 one (+12%); a prepared BN254 file's beacon hashing hides it in wall time (17 s more CPU). `a99f04f9` hashes each chunk beside its check and takes back about a fifth: 2.17, 5.59 and 17.21 s |
| gnark-witness-2 | The compiled-module cache was trusted on mode bits before an unsafe deserialize | Medium | Fixed, `28bc70a0`: owner, mode, one link, no symlink, directory checked the same way, SHA-256 key; off unix, where none of that can be checked, the cache is never used, `1edb492f` |
| formats-inputs-2 | `public.json` and `proof.json` field strings parsed in quadratic time before the range check | Medium | Fixed, `f524669d`: refused unparsed past the modulus's digit count |
| formats-inputs-4 | `input.json` objects parsed in time quadratic in their keys | Medium | Fixed, `db1a013c` |
| groth16-soundness-2 | A phase 2 of beacons alone passed every gate and is forgeable | Low (from medium) | Fixed as far as the format allows, `e2520649`, `76382573`: `zkey verify` reports each record's kind and warns; `--strict` refuses. It prints each record's type since `0097d7c4`, and `zkey export verificationkey` and `solidityverifier` warn on such a key and refuse it under `--strict`, `e4eb896d`. The kind is not hashed, so this catches a mistake, not a relabelled record |
| gnark-witness-5 | gnark-solver validates the r1cs through one mapping and solves through a second; a rewrite in between reaches unchecked reads and writes | Low (verifiers split) | Fixed, `af98c2b3`: `GnarkR1cs::read` reads the file once into memory, checks that copy and solves from it. No CLI or wasm path calls it |
| cli-supply-chain-4 | An executable that is not wasm, under the name `circuit.wasm`, ran natively with no opt-in | Low (verifiers split) | Fixed, `07b69d8b`, `dc6142fb`: only under `--native` |
| cli-supply-chain-3 | A failed self-verify told the user to re-run with `--self-verify=false` (finding 29) | Low (from medium) | Fixed, `b5f00748` |
| side-channel-secrets-1 | Blinders `r`, `s` went through variable-time products, `delta_g2 * s` by double-and-add | Low (from medium) | Fixed, `866dbd83`: the ceremony's constant-time ladders, on every backend. Stage 11's additions and normalisation after them branched on the blinded points until `8dafa914` (complete formulas, one constant-time inversion a batch); its products are one inversion-free constant-time ladder since `d7539055`, about a fifth of the cost |
| formats-inputs-8 | `input.json` values parsed in quadratic time with no cap | Low (from medium) | Fixed, `db1a013c`: reduced mod p as read, linear |

Lane evidence only, not verified:

| ID | Finding | Severity | Status |
|---|---|---|---|
| groth16-soundness-3 | The BN254 Solidity verifier read no `returndatasize`; on a chain without the precompiles its verdict was a bit of `vk_x` | Low | Fixed, `f8e19fee` |
| ceremony-phase1-10 | A ptau of beacons alone verified with nothing said | Low | `powersoftau verify` fixed as far as the format allows, `10b0079f`, `76382573`: warns; `--strict` refuses. **Open** for its consumers: `groth16 setup` takes such a ptau with nothing said, and `zkey verify --strict` over it passes a key with a real phase 2 contribution, though tau, alpha and beta are public and the key is forgeable (second pass) |
| ceremony-phase2-setup-10 | BN254 setup took ptau Lagrange G2 points with no subgroup check | Low | Fixed, `fb1c2a56` |
| formats-inputs-9 | The vkey and Solidity exports skipped the loader's point gates, so `alpha` at infinity exported | Low | Fixed, `0af0c6e7` |
| gnark-witness-4 | A gnark VK's IC point at infinity was taken silently, against its comment | Low | Fixed, `e4d20095`: warns naming the unbound input; `Strictness::Strict` refuses (no CLI command reads a gnark VK; gnark writes such keys) |
| formats-inputs-3 | Field strings took `+`, `_` and leading zeros, so `public.json` had many spellings | Low | Fixed, `f524669d`: digits only; leading zeros warn, `Strictness::Strict` refuses, and `groth16 verify --strict` since `a67d1c8f` |
| formats-inputs-6 | Setup ignores r1cs custom-gate sections 4 and 5, leaving those wires unconstrained | Info (from low, second pass) | Accepted, as snarkjs; setup says so on stderr since `1f6fb851`, and `groth16 setup --strict` refuses such a circuit, `a43ae01d` |
| ceremony-phase1-2 | An unprepared BLS12-381 ptau with G1 torsion always verified | Low | Fixed, `b93e29f0` |
| ceremony-phase1-4 | partialHash kept its byte count as a u32, so verify refused our own contributions from BN254 power 25 and BLS12-381 power 24 | Low | Fixed, `d4ca5c0c`: the high half in word 17; a file snarkjs wrote past 4 GiB, its count cut to 32 bits, verifies and exports its challenge since `50b4e1a5`, which recovers the count from the ceremony power |
| ceremony-phase1-6, ceremony-phase2-setup-3 | Verify hung on a beacon claiming exponent 63 | Low | Fixed, `10b0079f`, `e2520649`: over 2^36 refused before any round; `--max-beacon-exp` moves the bound, `76382573` |
| ceremony-phase1-9, ceremony-phase2-setup-4 | A record's kind and beacon parameters are covered by no hash | Low | Accepted: the snarkjs format; see residual risks |
| formats-inputs-7 | r1cs `nVars` was not bounded by the file, about 48 GB touched for a 100-byte file | Low | Fixed, `1f6fb851` |
| ceremony-phase1-11 | bellman contribute allocated from raw u32 counts | Info | Fixed, `587bf7da`, `ff41b1ea` |
| ceremony-phase2-setup-5 | Verify spilled its secret coefficients to 0644 scratch files | Info | Fixed, `77b7d2ab`: 0600 and unlinked once open |
| metal-2, metal-3, cuda-gpulayout-5, arith-cpu-4 | A key scale's readback took a zeroed product as the identity, and the secret readback compared 3 points | Low | Fixed, `5167ec74`: an identity out of a nonzero scalar is refused, both curves, Metal and CUDA; a BLS12-381 Metal public products piece zeroes its output first, so scratch reused from an earlier piece cannot stand in for an unwritten product, `b3814ff8`. Values are still sampled: a secret readback compares 3 points with the CPU, the rest on the curve only |
| metal-1 | The scrub trusted a bare Completed status | Low | Fixed, `7bb0bb61` |
| cuda-gpulayout-2 | The PTX cache was loaded with no owner, mode or symlink check | Low | Fixed, `2b88207c` |
| metal-6, cuda-gpulayout-4 | BN254 Metal and CUDA MSM partials are not range- or curve-checked | Info | Fixed, `75f25aeb`: every partial the combine reads is held below the modulus and to the curve, a failure a device fault that re-runs the batch or falls back; CUDA's check host-tested only |
| metal-4, cuda-gpulayout-7 | A u32 index in `msm.metal` wraps at about 2^28 points; the BLS12-381 CUDA MSM has no u32 guard | Low, info | Fixed, `10bce6db`: an MSM whose scalar, base or entry index would pass u32 is refused before anything is allocated, Metal BN254 and both backends' BLS12-381 |
| cuda-gpulayout-3, cuda-gpulayout-6 | CUDA left the BLS12-381 key split in device memory on error paths and never scrubbed the witness | Low | Fixed, `003f3280`; BN254's H handle and a BLS12-381 witness upload that fails partway, `de58591b`; compile-checked, not run on a device |
| wgpu-web-2, wgpu-web-5 | wgpu's pooled witness staging and the browser's cold-path copies were never zeroed | Low | Fixed, `25eaf7c0` |
| side-channel-secrets-4 | Zeroize ran on copies; secret scalars stayed in buffers freed by growth | Low | Fixed, `f7a5b188`; stages 10 and 11 borrow `r` and `s` from one holder zeroed on drop, and challenge contribute borrows tau, alpha and beta, `720de6b9`. The ladders under `secret::apply_key` still take the running power by value, and register spills are out of reach |
| cli-supply-chain-5 | Core files were off for `prove` alone | Low | Fixed, `c3ee7516`: every command, from the first line of `main` |
| cli-supply-chain-8 | The witness was written 0644 | Low | Fixed, `7bd8866d`: 0600; `wtns export json` too, `6743de58` |
| gnark-witness-9 | Scrub gaps in the wasm calculator and the gnark solver | Low | Fixed: wasm calculator `1924653c`, input values read into the field with no BigUint `741abcc2`, gnark-solver's `SolutionOf`, partial solves and hint scratch `aade75dc`. wasmtime frees the module's own state unscrubbed |
| formats-inputs-5 | `Witness::from_bytes` dropped its buffer unscrubbed on error | Low | Fixed, `f05bfe4d` |
| cli-supply-chain-6 | `G16_METAL_MSM_LEGACY_ACC` overrode `--constant-work` on Metal | Low | Fixed, `bfffe910` |
| side-channel-secrets-3 | DIT was never set | Low | Fixed, `1dcbcdcf`: set around the secret ladders on aarch64 with FEAT_DIT, and around contribute's step of the secret power from one chunk to the next, `f54ea7df`. M1 and M2 have no switch for their prefetcher; x86 has none a process can set |
| arith-cpu-2, arith-cpu-7 | The CPU `--constant-work` MSM still runs slower on a sparse witness | Low | Accepted; see residual risks |
| gnark-witness-3 | No store limits, and module-reported sizes trusted | Low | Fixed, `61406ad3`; `wtns calculate`, `wtns debug` and `groth16 fullprove` take `--witness-timeout SECS`, `7c0a4715` |
| cli-supply-chain-9 | Release workflow: unpinned choco, actions pinned by tag, no attestation, `--clobber` | Low | Fixed, `f82b82f9` |

Duplicates and leads folded into the rows above: gnark-witness-8 (formats-inputs-8),
ceremony-phase2-setup-6 (formats-inputs-6), side-channel-secrets-2 (cli-supply-chain-5),
arith-cpu-8 (side-channel-secrets-4, `f7a5b188`), gnark-witness-6 (gnark-witness-2) and
wgpu-web-4 (formats-inputs-5). metal-7 is fixed with metal-2 in `5167ec74`; cuda-gpulayout-8
with it in part and since `5e07fd1d` whole: a group FFT block read back, which can rightly
sum to the identity, is refused unless its outputs sum to its first input, BLS12-381 on
Metal and CUDA and BN254 G1 on CUDA. wgpu-web-6 is metal-6's class on wgpu, info and
**open**, caught by `prove`'s self-verify.

A second skeptic pass on 2026-12-22, against `b3814ff8`, read the fixes and re-ran the fix
tests and proofs of concept of nine rows above: groth16-soundness-3,
ceremony-phase2-setup-10, ceremony-phase1-2, arith-cpu-2, arith-cpu-7, metal-2 and
cli-supply-chain-6 held at low with their status as their rows give it; formats-inputs-6
went to info (a weak low at most), a circuit author's own misuse and not an attacker's
input; ceremony-phase1-10 held at low with its fix incomplete, as its row says. It also
noted that the Solidity fix covers only contracts snarkrs writes, as snarkjs' template
still reads no `returndatasize`.

Residual risks, plainly:

- **Witness timing under `--constant-work`.** The CPU's constant work sends a zero digit
  through a dummy XYZZ addition and a nonzero one through the batched affine fill, which
  costs less, so a witness of mostly zeros and ones proves slower than a dense one: 21% on a
  2^16-point BN254 G1 MSM and 34% on BLS12-381, one thread (arith-cpu-2, -7). BN254's gap
  also reaches `--backend metal` through the CPU's G2 share. On every backend which bucket an
  entry lands in, and so the addresses the accumulation touches, follows the witness.
  Constant work removes the zero and one shortcuts; it does not make proving constant time.
- **Kind and parameters are unhashed.** A ptau or zkey record's kind and a beacon's hash and
  exponent are in no hash of the chain, in snarkjs' format as in ours. Anyone can relabel a
  record, so `--strict` refuses an honest operator's chain of beacons alone and nothing
  more, and `--max-beacon-exp` only bounds the work a relabelled exponent costs. Only
  `powersoftau verify` reads a ptau's kinds: `groth16 setup` and `zkey verify` do not
  (ceremony-phase1-10).
- **Custom gates.** Setup ignores circom's custom-gate sections, as snarkjs does, so a
  circuit that uses them gets a key that does not constrain those wires. Setup warns, and
  `groth16 setup --strict` refuses.
- **GPU readback is sampled.** A key scale's products are refused when one comes back as the
  identity, but their values are compared with the CPU at sampled points only (the first,
  middle and last of a secret readback), and contribute does not verify its own output.
  BN254 MSM partials on Metal and CUDA are held below the modulus and to the curve, which
  misses a wrong point on it; group FFT blocks are held to their sum. A device fault or
  miscompile is caught downstream: by `prove`'s self-verify for a proof, and by the next
  party's `powersoftau verify` or `zkey verify` for a ceremony file.

## Found since the audit

**29. A hostile key with valid points leaks the witness through `C`.** Finding 1 zeroed
points; this one needs none. Shift the L base of one private wire by `E` and every load
check passes, yet `C` moves by exactly `w * E`, which whoever holds that key's trapdoor can
read back by computing the honest `C` from `A` and `B`. Run, not reasoned:
`snarkrs-groth16::prove::tests::a_shifted_l_query_leaks_through_c_and_only_the_checked_prove_stops_it`.
The defence is the self-verify that `prove` now runs by default: with `delta` nonzero in both
groups `A` and `B` are uniform, so a proof that verifies under a fixed key has `C` determined
by `A`, `B` and the statement. What is left is one bit per call, whether that check passed,
and the key chooses the linear condition on the witness that decides it. Only `snarkrs zkey
verify` against the circuit and the ptau closes that, and `prove_unchecked` is exposed to the
whole leak.

**30. The browser proved without checking.** The wasm prove path assembled its own proof and
returned it unverified, on the one backend whose key arrives from someone else and whose
shaders WebKit has miscompiled. Its warm and cold paths now draw, assemble and verify through
one function.

**31. A key with no phase-2 contribution was accepted.** `gamma_g2 == delta_g2` is what a key
looks like before phase 2, and anyone can forge against it with `A = alpha`, `B = beta`,
`C = -L`; the Foom and Veil verifiers were drained that way (zkSecurity, February 2026).
`ProvingKey::load` and `VerifyingKey::from_json` refuse it; the `_unchecked` loaders accept it
for development keys. `Blinding::AllowForBenchmarks`, passed to `ProvingKey::load_with`,
`prove_with` and `verify_with`, skips only this comparison and runs every other check. It
exists for the published ethproofs poseidon benchmark keys; `bench/csp` reaches it only under
`--allow-unblinded-zkey` and labels every row it measures `unblinded`.

**32. The wgpu floor profile has a capacity limit.** Under the browser's 128 MiB binding floor,
anon-aadhaar's G2 bases (140.9 MB) do not fit and the backend refuses with a clean error. The
`auto` profile, which is what the browser requests, raises the limit to what the adapter
grants. Chunking the base bindings is U15. Since `f8a06eb` the CSR, the base vectors and each MSM's scratch are cut into
pieces that fit a binding, and anon-aadhaar and a 2^22 key prove at the floor. The witness, the
scalar buffers and the NTT vectors are still bound whole, and are exactly 128 MiB at 2^22.

**33. The verifier exports accepted a key with no phase-2 contribution.** Finding 31 closed
proving against such a key, but `zkey export solidityverifier` and `zkey export
verificationkey` still read only the header and wrote `gamma == delta` out with exit 0, on
both curves, so `tiny_mul/c0.zkey` became a contract anyone can forge against with `A =
alpha`, `B = beta`, `C = -L`. Every verifier export now refuses it in the wording `prove`
uses: `solidity_verifier`, `vkey::export_verification_key` and formats'
`zkey_export_verificationkey`. `--allow-unblinded` on the CLI and the
`Blinding::AllowForBenchmarks` forms export it for development. snarkjs exports it without
asking, so this is a deliberate divergence; with the opt-in the bytes are snarkjs' again
(`exports_refuse_a_key_with_no_phase2_contribution`), and every contributed key exports as
before. gnark keys need nothing new: gnark's verifying key reader already runs
`check_structure`. `vkey::verification_key_text` on an in-memory key does not check; its
callers hold keys a checked loader produced.

**34. The trace exports shipped in the browser package.** `prove_trace`, `cpu_prove_trace`
and `bls_prove_trace` were `#[wasm_bindgen]` exports of the deployed wasm. A trace runs at
the public `TRACE_R`, `TRACE_S`, so its MSM rows and its proof are a function of the
witness alone, and it also printed an FNV digest of the whole witness: either one confirms a
guessed witness offline, and a low-entropy witness falls to enumeration. The three exports
are now behind `snarkrs-wgpu`'s `debug-trace` feature (`snarkrs-web`'s too), off in both
shipped packages and checked absent with `wasm-objdump`; `G16_WASM_DEBUG_TRACE=1 npm run
wasm` builds them for `?trace=1`, and `deploy.sh` refuses a package that has them. The CLI
keeps `snarkrs trace`, which many tests drive and which only ever sees witnesses on the
caller's own disk; its help now says the output reveals the witness and must not be shared
for a real one. The witness digest is gone from every trace: no comparison used it, and
`witness_len`, `public_digest` and the MSM rows still tell two witnesses apart.

**35. OS entropy came from `/dev/urandom` by hand.** `transcript::rng_from_entropy` opened
`/dev/urandom`, so the Windows binary could not contribute to or verify a ceremony, and the
BLS12-381 subgroup check's `os_rng` fell back to std's `RandomState` when the file would not
open, which is predictable on wasm32. Both now call `getrandom` 0.2.17 directly (the version
already locked): the ceremony returns an error and `os_rng` panics when it fails, and on
wasm32-unknown-unknown, where getrandom has no source without its `js` feature, `os_rng`
always panics (nothing in the browser packages calls it). The ceremony's 64 OS bytes, its
BLAKE2b state and digest, the ChaCha seed words and, on drop, the ChaCha state are zeroed,
and `prove`, `prove_unchecked`, `prove_from_rows` and `assemble` zero `r` and `s` once the
proof is assembled. Best effort, as for the contributor's secret: `Fr` is `Copy`, and the
copies taken by value stay in frames this never reaches. Proofs, ceremony outputs and
exports are byte for byte what they were.

**36. Contribute scaled the key by the secret in variable time.** `powersoftau contribute`,
`challenge contribute`, `zkey contribute` and `bellman contribute` multiplied every point by
powers of tau, alpha, beta or 1/delta through batched GLV ladders that recode each scalar as
a sparse wNAF (`batch::scale_in` on BLS12-381, `glv::mul_batch_in` on BN254): which ladders
add in a round, which table row each reads and how many rounds a batch takes all followed
the secret, the GLV split looped on its quotient estimate, and the shared inversion was
ark's variable-time one. The GPU key scale kernels were variable time too (zero-digit skips,
a digit-indexed table, branching formulas), and the pubkey points, the zkey header's delta
products and `1/delta` were ark double-and-add and binary GCD. A process on the same core
or machine timing a contribution could learn about the toxic waste. Every secret key now
goes through a constant-time ladder: a fixed-length split with masked corrections, every
part made odd and recoded in radix 16 with every digit odd and nonzero, each step scanning
all eight table entries under a mask, a fixed round count per batch (203 on G1 for both
curves, 143 on BLS12-381 G2, 151 on BN254 G2), and the shared inversion by safegcd, a
fixed count of masked divsteps (`fb4c7e4`; a fixed `x^(p-2)` chain before it). That is
`batch::mul_batch_secret_in` (BLS12-381, scalar and AVX-512 IFMA, `241dece`), `glv::secret`
(BN254, `cbe4689`, and eight ladders a vector on AVX-512 IFMA, `glv::secret::lanes`,
`df19963`), and `bls_sec_mul_g1/g2` on Metal (`ada48ac`) and CUDA (`61dffbc`),
one thread a point with complete formulas and selects only, whose dispatch shape depends
on the point count alone; on Metal which points go to the device and which to the CPU's
ladders also depends on how fast the two ran, since each takes points until they meet
(`G16_BLS_METAL_SECRET_CPU_SHARE_G1` and `_G2` fix the split by count). The powers `first *
inc^i`, the pubkey points, the header's delta products and `1/delta` use raw Montgomery
products and the same ladder (`7db3092`, `a3f7081`). Tests pin rounds, doublings, additions,
lookups and GPU dispatch shapes as equal across small, near-r, random, all-fifteen-digit and
edge scalars.
Beacons keep the fast path, since their key is a public function of the beacon hash. BN254
secret keys ran on the CPU ladder only from `cbe4689`, when Metal stopped receiving them;
Metal now runs `cer_sec_mul_g1/g2` beside it (`crates/metal/src/ceremony/secret.rs`), the
construction of `bls_sec_mul_g1/g2` on BN254's split, with the same split of a call by the
two sides' clocks (`G16_METAL_SECRET_CPU_SHARE_G1` and `_G2` fix it by count). Still following the
secret: an addition that meets its own table entry (about 2^-120 for a random key) is redone
by variable-time double-and-add on the CPU; `delta.is_zero()` before the inversion; the GPU
engines branch on whether an output is the identity, which is the published result. The
generated code has since been read at the instruction level (the audit section below): the
CPU ladders' lookup was not what this paragraph says it is (finding 39, fixed in `2836978`),
the BLS12-381 IFMA ladder had one more branch (finding 40, fixed in `339c5b0`), and Apple's
and NVIDIA's own device code is still unread.

**37. Contribute multiplied unchecked input points by the secret.** The decoders only
range-check coordinates, and no contribute command tested that a point it was about to scale
was on the curve or in the prime-order subgroup. A previous contributor (or whoever hands
over the file) could plant points of small or smooth order, off the curve on BN254 (the a=0
formulas never use b) or outside the subgroup on either curve, and the published products
`[tau^i]P` would then reveal the secret modulo that order: the invalid-curve and
small-subgroup setting, not only a timing one. On BLS12-381 such points also went to ark's
variable-time arithmetic. Since `84d9510` all four contribute commands check every point
they scale before the secret meets it (on-curve per point; BN254 G1 is prime order; BN254
G2 by the existing 10-combination sweep, at most 2^-130 to miss; BLS12-381 G1 and G2 by the
batched 0/1 subset check, 2^-64 a call with a fresh OS seed; bellman's delta points now
included) and refuse the file with the section and point named, writing no output
(`tests/secret_input.rs`, both curves, every scaled section, all four commands).

**38. `zkey verify` on BLS12-381 accepted L or H points outside the subgroup.** Present since
the first BLS12-381 `zkey verify` (`98d0c3f`). A final key whose L (section 8) or H (section 9)
point is the right point plus a G1 point of order prime to r passed all four verifies (`init`
and `r1cs`, exact and `--check=random`) at the first, a middle and the last position: section
8 meets only 32-bit scalars, whose sum tests no base; `bls::msm` sent a section 9 holding such
a point to the literal sum instead of refusing it; and both checks end in a pairing, which
cannot see that component. Run, not reasoned: the new test fails on `50007be` with
every tamper accepted. A proof's `C` then picks up the sum of `w_i * T_i` over the tampered
wires, and the blinders do not mask it, since they stay in the subgroup. Our checked `prove`
and `verify` refuse a `C` outside the subgroup, so with this repo such a key only fails to
prove; a prover without that check emits proofs a pairing-only verifier accepts and that
reveal private witness values modulo the order of `T` (the G1 cofactor is smooth: 3, 11,
10177, 859267, 52437899), and a verifier that checks `C` rejects honest proofs. That
consequence is reasoned, not run. Since `ffd930b` every chunk of sections 8 and 9 goes through
the batched subgroup check (2^-64 a call with a fresh OS seed) before its sum, and the refusal
names the section and point (`tests/bls12_381.rs`, both sections, three positions, all four
verifies). BN254 G1 has prime order, so there is no such gap there, but its L and H decoder
tested nothing on the curve and an off-curve point was caught only by the ratio check; it now
gets an explicit on-curve test (`tests/phase2.rs`).

**39. The CPU ladders' table lookup compiled to a branch on the secret digit.** Finding 36
says a table entry is read by scanning all eight under a mask. The source does
(`lookup` in `glv/secret.rs` and `bls12_381/batch/secret.rs`); the release binary does not.
`mask(idx == e)` makes its word from a `bool`, so the compiler knows every mask is all ones
or zero, rewrites the blend `y ^ ((x ^ y) & m)` as a select, and folds the seven selects
over the table into control flow: it compares the digit with the entry numbers, branches,
forms the address of the one matching entry and loads that entry alone. Read off the
disassembly of `589e4aad` built as the Makefile's release (fat LTO, one codegen unit,
rustc 1.99.1): on aarch64 a compare tree or chain in all four ladders
(`and w21, w11, #0x7f` .. `cmp w21, #0x3; b.le`); on x86_64 a jump table indexed by the
digit (`movslq (%rsi,%rdx,4), %rdx; addq %rsi, %rdx; jmpq *%rdx`) in BN254 G1, BN254 G2 and
BLS12-381 G1 and a chain of `cmp $k, %al; jne` in BLS12-381 G2. Both lookup sites of each
ladder (the top digit and the one in the round loop) have it, and on aarch64 each is
followed by a branch on bit 7 of the digit, its sign (`tbz w1, #0x7`). Per ladder body that
is 8 to 19 secret conditional branches on aarch64, and on x86_64 3 or 4 with two jump
tables or 15 without; over every copy the binary holds, 109 on aarch64 and 62 with 10 jump
tables on x86_64.
The branch taken and the address loaded give the index and the sign of every radix-16
digit of every part, which is the scalar: a power of tau times alpha or beta, delta or
`1/delta`. A process that can watch the contributor's branch predictor or cache, which is
the observer finding 36 set out to shut out, reads the toxic waste. The operation and
round counts that the tests pin are equal across scalars all the same, because every arm
of the branch does the same work, so no test saw it.

Affected, from `cbe4689` and `241dece` to `2836978`: every BN254 contribute command on every
CPU (BN254 secret keys run on the CPU ladder only), but for x86_64 with AVX-512 IFMA from
`df19963` on, whose lane ladder never had it; BLS12-381 contribute on aarch64 (Apple
silicon, Graviton), on x86_64 without AVX-512 IFMA and under `G16_BLS_LADDER_IFMA=0`; and on
aarch64 with a Metal key scale, the CPU's share of each section and the three products a
slab that the host recomputes to check the device. Not affected: the AVX-512 IFMA ladder,
whose scan blends under lane masks and keeps the digit as data, and, as far as their source
and clang's lowering of it show, the Metal and CUDA kernels.

Status: **fixed**, `2836978`: `select` passes its mask through `core::hint::black_box`, as
the last correction of `inv_mod_secret` already does (three lines a file; this was
`security/ct-audit/select-mask.patch`). In the rebuilt binary no conditional branch or
indirect jump of either scalar ladder follows a digit, on aarch64 or on x86_64 (the audit
section's table; 109 and 62 with 10 jump tables before), every digit mask is kept as data
(`digit_scan.py`), and the sign branches are gone (25 `tbz` on bit 7 to 0 on aarch64). Its
cost is a stack round trip per mask, eight a lookup (seven entries and the sign) besides the
denominators' and the additions' selects. Measured where the scalar ladders run, a
c7i.2xlarge with `G16_GLV_SECRET_IFMA=0` and `G16_BLS_LADDER_IFMA=0`, 8 threads, pinned
entropy, interleaved with the build before it, medians of 7 at power 16 and 3 at power 19,
in seconds: BN254 `powersoftau contribute` 2.63 to 2.73 and 20.66 to 21.41, `zkey
contribute` at 60k and 480k constraints 0.785 to 0.825 and 6.05 to 6.40; BLS12-381 4.70 to
4.88 and 37.53 to 38.80, 1.47 to 1.55 and 11.40 to 12.05. That is 3.4 to 3.9% on
`powersoftau contribute` and 5.1 to 5.9% on `zkey contribute`. With the IFMA ladders on,
which do not use this `select`, nothing moved (BN254 0.938 and 0.938, 6.99 and 7.00;
BLS12-381 1.48 and 1.49, 11.53 and 11.53). Every output is byte for byte the one before.
`black_box` promises nothing, so what keeps this closed is rereading the disassembly
(`security/ct-audit/run.sh`, which exits 0 on `339c5b0`) whenever the toolchain, the profile
or these files change.

**40. The IFMA ladder branched on a 52-bit prefilter of its denominators.** `run_secret`
tested a round's denominators with `maybe_zero`, which compares only the low 52-bit limb of
each lane with the low limbs of a few multiples of `p`, and entered the full `is_zero` and
`flag_lanes` only `if same != 0` (`ifma/ladder.rs:1034`, and `:1055` for a doubling's `y`,
as of `589e4aad`). The full test is finding 36's flagged ladder, about `2^-120`. The
prefilter's branch (`kmovw %k2, %ecx` .. `xorb $-0x1, %al; je`) was taken whenever one
lane's low limb matches: on G1 about `8 * 2^-52` a lane an addition (the multiples `2p ..=
9p`) and `4 * 2^-52` a lane a doubling (`0 ..= 3p`), so `2^-42` a point over its 68
additions and 128 doublings, about `2^-22` for a contribution of `2^20` points and `2^-13`
for the `2^29` G1 points of a power-27 phase 1. On G2 both components' limbs must match,
about `2^-98` a lane. Taken, it tells an observer that 52 bits of `x(q) - x(acc)` or of `y`,
in one of eight ladders at a known round, equal one of at most eight known values. No way
from that to the key is known. It was a branch on a value that follows the secret all the
same, and the only one left in the IFMA ladder (11 conditional branches and one indirect
call over the binary's copies). Status: **fixed**, `339c5b0`. The guard is gone: every round
compares every limb of every lane with every multiple of `p` its bound allows (`zero_in`:
`2p ..= 9p` for a G1 addition and `0 ..= 3p` for a doubling, `2p ..= 11p` and `0 ..= 8p` a
component on G2), which is `is_zero` over the range the prefilter named, 64 and 32
`vpcmpeqq` a group a round on G1 and 160 and 144 on G2; the mask is ORed into a byte a
group, which the lanes' flags are read from once at the end, where `flag_lanes` branched a
lane; and the denominator is swapped by the same mask. This is what the BN254 lanes already
did. In the rebuilt binary the ladder has no branch on a mask: `run.sh` counts 0 secret on
x86_64, and `digit_scan.py`, which now follows every `k` register moved to a general one,
finds 12 such moves in its copies and none that reaches a branch (22 that do in the build
before). Cost on the c7i.2xlarge, method as finding 39's, IFMA on, against the build with
finding 39's fix alone: BLS12-381 `powersoftau contribute` 1.485 to 1.519 at power 16
(medians of 9) and 11.56 to 11.73 at power 19 (of 3), `zkey contribute` 0.446 to 0.457 at
60k constraints and 3.35 to 3.43 at 480k: 1.5 to 2.5%. BN254 does not run this code. Every
output is byte for byte the one before, with the IFMA ladder and without it, and the scalars
that take the exit still come out right through it: in `special_scalars_and_points` 5 G1 and
10 G2 ladders leave the batch, the count before the change and the scalar ladders' count.

## Instruction-level audit of the constant-time paths

Run on 2026-12-11 against `589e4aad`, and again the same day against `339c5b0`, which has
both fixes and the BN254 IFMA lanes (`df19963`); the numbers below are the second run's. The
binaries read are built on the Mac (the x86_64 one cross-linked with cargo-zigbuild and
never executed); the timings and tests of the fixes ran on a c7i.2xlarge. Finding 36 ended
on the admission that nobody had read the generated code. This section is that reading:
every place a contribution's private scalar is computed with, as compiled. Findings 39 and
40 came out of the first run and everything else it covered held; the second run finds
nothing that follows a secret, and `run.sh` exits 0.

Run again on 2026-12-29 against `920ac142`, with the secrets in locked memory: `run.sh` exits 0
on `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu`. A ladder's entry now goes into a
`Locked`, whose bounds check on the position the compiler puts on the line of the lookup's call:
every branch there, 14 on aarch64 and 10 on x86_64, ends in `panic_bounds_check`. The other two
targets were not read again.

**What was read.** The release binary, `cargo build --release -p snarkrs --bin snarkrs
--features metal,cuda`, for `aarch64-apple-darwin` and for `x86_64-unknown-linux-gnu` with
`-C target-feature=+adx,+bmi2` (the Makefile's `release-build`), rustc 1.99.1 (the pinned
1.99.0 has no Linux target installed here), with `debug = "line-tables-only"` added so that
an instruction can be traced to a source line. Line tables do not change the code: against a
second build with the shipping profile, the audited functions are the same instruction for
instruction on aarch64 (`same_code.sh`: 272 bodies, 385,341 instructions of which 55 are
the nops padding a body's end, equal mnemonics and register operands; constants sit at
different addresses), and on x86_64, whose release link carries no symbol table, all 264
function bodies, 399,049 instructions, are found whole in the shipping build's `.text`
(`find_code.py`). Those two comparisons are on `a5784cd2` (rustc 1.99.1); the first run's,
on `589e4aad`, were 293 bodies and 394,425 instructions, and 244 and 358,657.

**Which functions.** `security/ct-audit/functions.re`, by name: the two ladders
(`glv::secret`, `bls12_381::batch::secret`) with the closures and pool tasks instantiated
from them, the BN254 lane ladder (`glv::secret::lanes`, with `ifma::invert_secret`, `leave`
and the `Blk` kernels that are not inlined into it), the splits (`decompose_limbs`,
`decompose4_limbs`, `split_lambda`, `split_z`), both safegcd inversions (`inv_mod_secret`,
BLS12-381 `RawFq::inv_ct`), the IFMA ladder (`run_secret`, `invert_fixed`, `pop`, `mul_wide`,
`sqr_wide`, `leave`), what the device engines do on the host (`accel::secret::powers`,
`split_words`, `normalize`, their BN254 twins in `glv::secret::device`, and the Metal and
CUDA `ceremony::secret` modules with the Metal engines' `secret_` methods), and the key
itself (`fr_from_rng`, `calculate_pubkey`, `create_ptau_key`, `create_delta_key`,
`secret_mul_g1/g2`, `secret::invert`). The field kernels are inlined into these. Callees
outside the list were read from `branches.py --calls`: the allocator, the pool, panics, the
variable-time `RawFq::inv_vartime` and `ifma::invert` (reached from the table of odd multiples only,
which is built from the points), and `exact` and `exact_sum`, finding 36's redo path. No
division instruction appears outside the pool's chunk arithmetic.

**How a branch is judged.** `branches.py` disassembles the functions (llvm-objdump 23.1.1
from the toolchain's llvm-tools) and lists every conditional branch (`jcc`; `b.cc`, `cbz`,
`cbnz`, `tbz`, `tbnz`), every indirect jump or call, and every memory operand with an index
register. `cmov`, `setcc`, `csel` and `csetm` are data flow and are not counted. Each is
given its inline stack by llvm-symbolizer 23.1.4 and sorted:

- `loop`: the end test of a range or slice iterator (`core::iter`, `core::slice::iter`).
- `check`: a bounds, capacity or unwrap check (`core::slice::index`, `alloc::raw_vec`,
  `core::option` and the like).
- `runtime`: code with no frame of this workspace in its stack, the thread pool, the
  allocator, locks.
- anything else by its line in this workspace, looked up in `security/ct-audit/lines.tbl`,
  which gives every such line a class and a reason: `public` (a count, a length, a
  position, an input point, a published result), `documented` (follows the secret only in
  a case this report names: finding 36's flagged ladder, `delta.is_zero()` and the identity
  of a result, and the comparisons against a modulus discussed under the table), or
  `secret`. A line the table does not have fails the run.

`loop` and `check` are public because of the source, not the tool: no range bound, slice
length or index in these functions is computed from a scalar, a digit or a field element
(the digits are stored and read by position). That was read, line by line, and is the part
of this audit that is an argument and not a count. Two direct checks back it where it
matters most. `digit_scan.py` finds every `& 0x7f`, the only place a digit becomes a table
index, and reports whether a compare and a branch follow it: on `589e4aad` every scalar
ladder, 10 bodies on aarch64 and 8 on x86_64, and only the two IFMA scans kept as data; on
`339c5b0`, all kept as data on both. In the IFMA ladders, where digits and zero tests live
in vectors and `k` registers, it follows every `k` register moved to a general one to the
first instruction that sets the flags from it: 19 such moves, 12 in the BLS12-381 ladder's
copies and 7 in BN254's, every one into the OR of a group's flag byte or the AND with a keep
mask, none read by a branch, `setcc` or `cmov` (the build before finding 40's fix has 22
that are). The tables' functions are left out of that scan: they are built from the points
alone and branch on their masks by design. And the `black_box` masks of `inv_mod_secret`
survive: its only branches are the two loop counters, on both architectures (`update_de_62`
is inlined on aarch64 in this build, where the commit that added it saw a call).

**Result.** Every copy the binary holds of a function is counted (a generic instantiated
by four crates is four bodies). Columns are conditional branches by class, indirect
transfers by class, and the verdict: pass where nothing follows a secret.

| Function group | Build | Bodies | Instructions | Conditional branches | loop / check / runtime / public / documented / secret | Indirect: runtime / public / documented / secret | Verdict |
| BN254 IFMA lanes, G1 | x86_64 | 6 | 15294 | 134 | 67 / 41 / 0 / 26 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BN254 IFMA lanes, G2 | x86_64 | 8 | 24552 | 130 | 65 / 40 / 0 / 25 / 0 / 0 | 0 / 11 / 0 / 0 | pass |
| BN254 IFMA `invert_secret`, `leave` | x86_64 | 3 | 2275 | 1 | 1 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BN254 ladder, G1 | aarch64 | 17 | 19598 | 331 | 78 / 125 / 73 / 53 / 2 / 0 | 10 / 2 / 0 / 0 | pass |
| BN254 ladder, G1 | x86_64 | 21 | 18887 | 371 | 97 / 119 / 92 / 60 / 3 / 0 | 6 / 5 / 0 / 0 | pass |
| BN254 ladder, G2 | aarch64 | 14 | 29833 | 338 | 81 / 129 / 73 / 52 / 3 / 0 | 10 / 2 / 0 / 0 | pass |
| BN254 ladder, G2 | x86_64 | 16 | 32079 | 364 | 99 / 110 / 90 / 62 / 3 / 0 | 7 / 5 / 0 / 0 | pass |
| BN254 split | aarch64 | 2 | 509 | 0 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BN254 split | x86_64 | 2 | 346 | 1 | 1 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BN254 safegcd `inv_mod_secret` | aarch64 | 1 | 504 | 2 | 2 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BN254 safegcd `inv_mod_secret` | x86_64 | 1 | 681 | 2 | 2 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BLS12-381 IFMA `pop`, `mul_wide`, `sqr_wide`, `leave` | x86_64 | 5 | 2619 | 0 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BLS12-381 IFMA ladder, G1 | x86_64 | 14 | 24237 | 743 | 247 / 189 / 59 / 248 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BLS12-381 IFMA ladder, G2 | x86_64 | 14 | 35384 | 715 | 278 / 194 / 3 / 240 / 0 / 0 | 0 / 13 / 0 / 0 | pass |
| BLS12-381 IFMA `invert_fixed` | x86_64 | 1 | 3631 | 2 | 1 / 1 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BLS12-381 scalar ladder, G1 | aarch64 | 37 | 102967 | 1273 | 368 / 531 / 219 / 151 / 4 / 0 | 30 / 5 / 0 / 0 | pass |
| BLS12-381 scalar ladder, G1 | x86_64 | 27 | 71426 | 1053 | 343 / 409 / 178 / 120 / 3 / 0 | 12 / 14 / 0 / 0 | pass |
| BLS12-381 scalar ladder, G2 | aarch64 | 35 | 177717 | 1227 | 367 / 474 / 219 / 153 / 14 / 0 | 30 / 5 / 0 / 0 | pass |
| BLS12-381 scalar ladder, G2 | x86_64 | 25 | 128333 | 1027 | 366 / 358 / 178 / 112 / 13 / 0 | 12 / 13 / 0 / 0 | pass |
| BLS12-381 split | aarch64 | 2 | 266 | 1 | 1 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BLS12-381 split | x86_64 | 2 | 336 | 1 | 1 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |
| BLS12-381 safegcd `RawFq::inv` | aarch64 | 1 | 1047 | 3 | 2 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 | pass |
| BLS12-381 safegcd `RawFq::inv` | x86_64 | 1 | 1311 | 3 | 2 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 | pass |
| Device host: powers, split, normalize | aarch64 | 147 | 52897 | 2471 | 94 / 350 / 1489 / 421 / 117 / 0 | 188 / 86 / 0 / 0 | pass |
| Device host: powers, split, normalize | x86_64 | 100 | 33188 | 1867 | 95 / 205 / 1220 / 285 / 62 / 0 | 96 / 31 / 8 / 0 | pass |
| Key and header: draw, pubkey, delta, 1/delta | aarch64 | 13 | 2971 | 72 | 15 / 30 / 0 / 11 / 16 / 0 | 0 / 0 / 0 / 0 | pass |
| Key and header: draw, pubkey, delta, 1/delta | x86_64 | 14 | 3711 | 105 | 18 / 30 / 0 / 31 / 26 / 0 | 0 / 20 / 0 / 0 | pass |
| CPU dispatch `apply_secret_key` | aarch64 | 2 | 88 | 2 | 0 / 0 / 0 / 2 / 0 / 0 | 0 / 2 / 0 / 0 | pass |
| CPU dispatch `apply_secret_key` | x86_64 | 2 | 94 | 0 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | pass |

Verdicts: every group passes. On `589e4aad` the scalar ladders failed on the lookup and on
nothing else (finding 39: 109 secret conditional branches on aarch64, 62 and 10 jump tables
on x86_64) and the BLS12-381 IFMA ladder on the prefilter and on nothing else (finding 40:
11 and 1). What is left as `documented` in the ladders is the zero test of a denominator,
which x86_64 compiles as a branch around loading `1` and aarch64 as a select, and the
flagged ladder's redo; the IFMA ladders have none, their zero tests being masks. The splits,
both safegcd inversions, `invert_fixed`, `invert_secret`, the IFMA field kernels, the powers
and `1/delta` (`fr_pow` branches on the exponent's bits, which are public), the host side of
the device ladders and the key draw pass: no branch, indirect transfer or indexed operand in
them follows a secret. In the key draw, `sample_limbs` and `fr_from_montgomery_le` compare
the drawn limbs with the modulus most significant limb first, as rejection sampling must;
that says whether a draw was kept and, with probability `2^-62`, that its top limb equals
the modulus's. `Reduced::reduced` does the same to every coordinate a device returns,
against `p`. The 11 public indirect transfers of the BN254 G2 lanes are calls of `memcpy`
through the GOT in the zigbuild link, two in the ladder (640 bytes each) and nine in the
tables.

**The BN254 IFMA lanes** (`glv::secret::lanes`, `df19963`), against what the first run said
their audit owed, on x86_64, the only target that has them. (1) `run.sh` has their functions
in `functions.re` and their lines in `lines.tbl`: 0 secret, and the scalar path they fall
back to is the BN254 ladder rows of the table, also 0. `ladder::<V>` and `ladder::<V2>` have
22 conditional branches each: 21 are the end tests of the loops over groups, digits, parts
and the window, and one is `if i + 1 < c.nd`, the round's position. `scan`, `add_with`,
`dbl_with` and `V2`'s `sqr` have none; `invert_secret` has its lane counter. (2) The scan
reads every entry of every lane: `scan::<V2>` loads all 160 limb vectors of a part's eight
entries (20 for entry 0, 140 as the memory operand of a masked move), the index is compared
in the vector (`vpcmpeqb` with a constant, then `vptestmd` into a `k` register, seven times)
and no `bool` is made of it. The digit bytes go from memory into a vector by `vpinsrb`;
`digit_scan.py` has no `& 0x7f` in a general register to report there, and its lane-mask
scan is clean. (3) No prefilter: the exit test is `is_zero`, a conditional subtraction, an
OR of the limbs and one compare, every round, and its mask is ORed into the group's flag
byte (`kmovw %k1, %edx; orb %dl, (%r12,%rcx)`). (4) Signs, the even correction and the keep
masks are `k` registers: the bits of `neg` and `even` are gathered by shifts and ORs into a
byte and moved to a `k` register, and the 7 moves the other way in the two ladders feed the
flag byte's OR or the AND with the keep mask. No `cmp` and `jcc` reads any of them, by
`digit_scan.py` and by the line table, where a branch on `Call::bits`, `scan`, `dbl_round`,
`add_round` or the even correction would fail the run. (5) The lanes past the last ladder
repeat it (`lane` is `min(8g + l, n - 1)`, a `cmov` on sizes), so no mask depends on which
lanes are padding, and their flags are dropped by position. (6) The shared inversion is
`invert_secret`: one call of `inv_mod_secret` on the product of the lanes' norms, which is
not zero because a zero denominator was swapped for one before its norm was taken and the
norm of a nonzero `Fq2` is not zero. The lanes are joined and split by fixed permutes and
constant masks; the only compare against the modulus on the way is `cond_sub`'s, a
`vpcmpgtq` into a mask and a masked move, and the 48 `cmovae` of the raw field products.
`leave` has no conditional branch. (7) The 5-limb lanes' conditional subtractions and
carries are masked moves and shifts in the disassembly: `add_with::<V>` is 707 instructions
with 5 `vpcmpgtq` and 42 masked or plain `vmovdqa64` and no branch, `dbl_with::<V>` 866 with
6 and 32, `V2`'s 1,975 and 2,017 with 20 and 22. (8) The pinned operation counts hold:
`constant_work_g1` and `constant_work_g2` run both ladders on the c7i and pin the lanes'
rounds, doublings, additions and lookups to the scalar ones' across the scalar families (msm
lib tests, 115 passed there). Not constant time by design, as before: the tables, which are
multiples of the points alone and use the variable-time inversion, and the redo of a flagged
ladder.

**Metal.** `bls_sec_mul_g1` and `bls_sec_mul_g2` in `ceremony_secret.metal`, after the
emitted prelude. `xcrun metal` needs the Metal Toolchain component, which is not installed
here and was not installed for this, so AIR was not produced. Two stand-ins: the source,
read (every `if` and loop bound is over the thread's position, the part number, the digit's
place or a constant; `bsec_bits` indexes the scalar words by the digit's place; the table is
scanned by `bsec_eq` masks; the field's conditional subtraction is `select(s, d, take)`),
and the same text compiled as C++17 by clang 23.1.4 through `msl_shim.h` (a ten-line shim:
address-space words dropped, `select` as a ternary) with `ir_taint.py` over the IR, which
marks the scalar words secret and follows them through every instruction, stack slot and
call, and marks `out` the same, since a ladder cut into two dispatches (G2's) reads its
accumulator back from there, and leaves `tabs` unmarked, where such a ladder keeps the
point's odd multiples between its dispatches: 17 conditional branches in the G1 kernel body
and 15 in G2, none secret; none in the complete addition and doubling; one loop counter in `bls_fq_mul`;
no secret index. The same pass marks the three branches of `bsec_load` when the input point
is called secret, so it does see them. What Apple's compiler and the GPU driver make of a
`select` cannot be read from here.

**Metal, BN254.** Added on 2026-12-21, with the engine. `cer_sec_mul_g1` and
`cer_sec_mul_g2` in `shaders/ceremony_secret.metal`, compiled after `bn254_fr.metal` and
`msm.metal`, whose field layer and complete formulas the constant-work MSM already runs on
witness scalars. The kernels a beacon keeps (`cer_apply_key_*`, and `fft_product`) skip zero
digits, index a table by the digit and add by formulas with cases, which is why `cbe4689`
took contributions off this device; this one has none of the three. The source, read: every
`if` and loop bound is over the thread's position, the part number, the digit's place or a
constant; `sec_bits` indexes the split's words by the digit's place; a part's sign is a bit
of its top word, moved into a mask and XORed into the digit's; the table is scanned by
`sec_eq` masks; the field's conditional subtraction is `select(a, red, take)`. The same
stand-in as above (`gpu.sh`, the text as C++17 through `msl_shim.h`, with `msm.metal` cut
at `MsmParams`: its kernels use words the shim lacks and the ladder calls none of them)
and `ir_taint.py` from the scalar words and `out`: 14 conditional branches in the G1 kernel
body and 15 in G2, 9 and 20 variable indices, none secret; none in `pt_add` and `pt_dbl`;
one loop counter in `fq_mul`; two branches on the part number in G2's `sec_endo`. Marking
the input points secret instead flags the infinity test of the load, so the pass reads the
body. What Apple's compiler and the driver make of it was not read, as for BLS12-381. On
the device, a piece's wall time at 2^17 G1 and 2^15 G2 products was 835 to 881 k/s and 219
to 220 k/s in each of the five scalar families of the CPU ladder's test, zero and the
splits' edges among them (`secret_throughput`): a timing this coarse says the dispatch
does not follow the scalar and no more.

Its host side (`snarkrs_msm::glv::secret::device` and `snarkrs_metal::ceremony::secret`:
the powers, `split_words`, `normalize`, the queue the two sides share and the readback's
checks) is in `run.sh`, 0 secret and 0 unlisted on aarch64, the only target with Metal:
34 bodies, 14,474 instructions, 893 conditional branches (97 loop, 204 check, 229 runtime,
306 public, 57 documented) and 35 indirect transfers (32 runtime, 3 public). `split_words`
has no conditional branch of its own; what is `documented` beside the spot check's ladder is
`normalize`'s test of `Z` for the identity, which is the published result, and `Reduced`
on a coordinate read back, a compare against `q` most significant limb first. Which side
a point goes to follows the two sides' clocks, and both sides' ladders run the same
operations whatever the scalar, so the clocks carry none of it. `functions.re` had named
the Metal engines' secret paths by module, `ceremony::secret::`, which matches a free
function and not a method of `BlsMetalCeremony` or `CeremonyKernels`, whose symbols carry
the type's path: `secret_submit` and the workers' closures of the BLS12-381 engine, 41
symbols on aarch64, were in no run before this one. The list now names both types'
`secret_` methods, and with them read the BLS12-381 device host group on aarch64 is 219
bodies and 65,945 instructions, against 133 and 50,997 by the old list on the same tree,
nothing in it secret; the lines that turned up unlisted were `dispatch_1d`'s thread count,
BN254's `from_affine` on an input point's infinity flag and `Reduced`. `run.sh` exits 0
on this tree for both targets.

**CUDA.** NVRTC needs a device, so its PTX was not inspected. `secret.cu` as
`source_secret` assembles it was compiled by clang's NVPTX back end for sm_75 at `-O3`
(the harness of `the_unit_compiles_to_ptx_with_clang`): the PTX has 17 and 26 conditional
branches in the two kernels and 12, 8, 36 and 22 in the G1 and G2 addition and doubling,
no indexed branch, and `ir_taint.py` over the IR finds every one of them public (loop
counters, the thread index against `n`, the input point's infinity test) and no secret
index. Field selects are `selp` in that PTX. NVRTC's own optimiser and the driver's JIT
are not clang, so this is evidence about the source, not about the device.

**Limits.** The CPU verdicts are a classification by source line, backed by reading, not a
taint proof over machine code. Two of the Makefile's four release targets were built and
read in this run, `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu`, and LLVM made a
different shape of the same lookup on each. The other two were first read on `d54db02a`:
`aarch64-unknown-linux-gnu`, and `x86_64-pc-windows-gnu` in place of the shipped
`x86_64-pc-windows-msvc`, which does not link here (the same LLVM codegen and Win64 ABI
under another linker and C runtime). On that tree, stage 11's constant-time ladder
(`d7539055`) among its rows, `run.sh` exits 0 on all four builds, all 58 function group rows
pass and `digit_scan.py` is clean on each. The archives a release ships are built on CI
runners, and none of them was disassembled. The x86_64 binary that was read
(rustc 1.99.1, cross-linked) is not the one that was timed and tested on the c7i (rustc
1.100.1, built there with the same flags), which was never disassembled; reading that one
is left for a later run on the box. Timing that depends on operand values inside one
instruction (none of `mul`, `umulh`, `mulx`, `vpmadd52` is known to on these cores) and the
microcode of the GPUs are out of scope.

**Reproduce.**

```sh
# CPU: build both targets, sort every branch, scan the digits and the lane masks, print the
# table (exit 1 if anything is secret or unlisted; 0 on 339c5b0). About 12 minutes of builds.
sh security/ct-audit/run.sh /tmp/ct-audit
# The same with aarch64-unknown-linux-gnu and x86_64-pc-windows-gnu as well (0 on d54db02a).
sh security/ct-audit/run.sh /tmp/ct-audit aarch64-linux windows
# One line's instructions, for example the BLS12-381 lookup:
python3 security/ct-audit/branches.py <binary> 'batch::secret::(mul_batch_secret_in|ladders)' \
    --lines --show=crates/msm/src/bls12_381/batch/secret.rs:563 --context=8
# After a change to the files lines.tbl names: its rows moved by the diff since the commit
# it was written for, the ones to read again named on stderr.
python3 security/ct-audit/remap_table.py security/ct-audit/lines.tbl <commit> > /tmp/new.tbl
TABLE=/tmp/new.tbl sh security/ct-audit/run.sh /tmp/ct-audit
# The audited code against the shipping profile's (second argument built without line tables):
sh security/ct-audit/same_code.sh <aarch64 binary> <aarch64 shipping binary>
python3 security/ct-audit/find_code.py <x86_64 binary> <x86_64 shipping binary>
# Devices: sources as the backends assemble them, PTX and IR by clang, the taint pass.
sh security/ct-audit/gpu.sh /tmp/ct-audit-gpu
```

## What we checked, and how

Four dimensions, each read line by line and then attacked.

**Untrusted inputs** (`snarkrs-formats`). Every line of `binfile.rs`, `lib.rs` and `wtns.rs`
read. Then **60 crafted mutants** of `bench/artifacts/tiny_mul/circuit.zkey` and
`circuit.wtns` plus two live timing races against the 94 MB `js_16x16_d32` key, all run
through the release binary (then `g16`, now `snarkrs`). Executed, not reasoned: the 34 GB allocation, the SIGBUS,
the SIGABRT, and the zero-knowledge break all have run output behind them.

**Verifier soundness** (`crates/groth16/src/verify.rs`, `bin/snarkrs/src/json.rs`, the vkey reader
in `snarkrs-formats`). A probe binary outside the repo linked against the real crates and run
against the real `js_2x2_d16` artifact. Re-randomisation, non-canonical encodings, the
infinity cases and the degenerate-key case were all executed. A genuine order-10069 twist
point was constructed to test the G2 subgroup check rather than assuming it works.
arkworks 0.5.0 sources were read to establish what arkworks does and does not check.

**Leakage** (blinders, randomness, side channels, residual data). The randomness path was
verified by reading the resolved dependencies under `~/.cargo/registry`, not the docs:
`Cargo.lock` pin, `ark-std`'s `pub use rand`, `ThreadRng`'s ChaCha12 core, its `CryptoRng`
impl, and the `pthread_atfork` reseed handler. The witness sparsity of every benchmark
artifact was measured with a throwaway parser. Three CLI runs were compared for proof
distinctness. The timing correlation itself was inferred from code structure plus the
published Zcash measurement, not re-measured here.

**GPU backend** (Metal, as the model for the CUDA port). All 1158 lines of `msm.metal`
read plus the host code that drives it. `cargo test --workspace --release --features
metal` run: green. The race-freedom argument, the addition-formula guards, the buffer
initialisation table and the window-sizing bound were established by reading, not by
instrumenting the GPU.

**Adversarial tests**, all executed. Roughly 2,000 proofs across six artifacts with fresh
blinders, 200 genuinely different statements on `tiny_mul` (not just different blinders),
144 proofs from 8 threads sharing one `PreparedCircuit`, 42 degenerate-blinder corners,
CPU versus Metal at pinned blinders, 40 single-bit coordinate flips per fixture, element
substitution and cross-proof splices, infinity in every position, negation of every
element, wrong public inputs of every shape, wrong-length witnesses through all three
entry points, and a constant-one wire set to 0, 2 and `r-1`.

**No test suite found a prover defect.** Every proof produced by an honest key and an
honest witness verified, under our verifier, and (for the shipped artifacts) under snarkjs
and rapidsnark. Every case that should reject, rejected, with the right error variant.
The findings below all come from the audits.

## Findings

Severity is real exploitability, not theoretical class. `[I]` inputs, `[S]` soundness,
`[L]` leakage, `[G]` GPU.

### Critical

**1. `[I]` A malicious zkey can silently destroy zero knowledge while proofs still verify.**
`binfile.rs:214-237` maps affine `(0,0)` to the identity, which is correct for
ffjavascript's encoding. But arkworks' `is_on_curve` and
`is_in_correct_subgroup_assuming_on_curve` both return true for the identity, so the six
header checks at `lib.rs:158-163` pass on an all-zero point. Zero `beta_g1`, `delta_g1`
and the whole of `b_g1_query` (section 6) and the blinding collapses: `pib1` becomes the
identity and the proof is an honest one at `r = 0`.

CONFIRMED by running: three proofs from the mutated `tiny_mul` key, each `verify: OK`
against the **untouched genuine `vkey.json`**, with `pi_a` bit-identical every time. None
of the three edited quantities appears in the verification key, so no verifier anywhere
can detect this: not ours, not snarkjs, not rapidsnark. `pi_a = alpha + sum w_j A_j` is
then a deterministic function of the full witness, which is a witness-confirmation oracle
and, for any low-entropy witness field, outright recovery.

Status: **open**. Fix is two O(1) gates: reject `is_zero()` on all six header points (they
are `[x]_1` and `[x]_2` for nonzero toxic waste and can never legitimately be infinity),
and reject an all-identity query section. Neither can false-positive on a real snarkjs key.

### High

**2. `[I]` `domainSize` allocation bomb: 34 GB from a 4 KB file.** `lib.rs:130-135` bounds
`domain_size` only to nonzero-power-of-two, so `2^31` survives. `lib.rs:255` and `:283`
then size four `u32` vectors of `domain_size + 1` from it. The check that refutes the lie,
`expect_records` on section 9, runs five statements later at `lib.rs:151`. CONFIRMED:
`2^24` costs 275 MB and 0.09 s, `2^29` costs 8.6 GB and 2.92 s, `2^31` costs
34,366,930,944 bytes and 11.49 s, all before erroring on section 9. Same class as
CVE-2024-50354 in gnark. Status: **open**. The fix is pure reordering plus one bound
(`domain_size <= 1 << Fr::TWO_ADICITY`), and it also closes finding 17.

**3. `[I]` Query sections 5 to 9 are never validated.** Deliberate, for load performance,
and documented at `lib.rs:153-157`. CONFIRMED: bit flips in `a_query[0]`, `b_g2_query[0]`
and `h_query[0]`, and `a_query[0] = (1,0)`, all **proved successfully** and emitted
off-curve `pi_a`, `pi_b`, `pi_c`. Section 3 (`ic`) is the control and fails correctly at
load. G2 has a large composite cofactor, so an on-curve off-subgroup base leaks witness
bits with no off-curve trickery, and it composes with finding 1. Status: **accepted risk
for a trusted key, open for proving-as-a-service**. The fix is a cached batched
random-linear-combination check, one MSM per section, behind
`ProvingKey::load_untrusted`, not a per-point check on the hot path.

**4. `[G]` No `MTLCommandBuffer` status or error is ever checked.** Six commit sites:
`msm.rs:636-637`, `msm.rs:746-747`, `stages.rs:527-528`, `:558-559`, `:567-568`,
`:585-586`. Exhaustive grep for `.status()`, `.error()` and `add_completed_handler`
returns zero hits. `waitUntilCompleted` returns normally on
`MTLCommandBufferStatusError`, and the next statement is `read_back` on a **pooled**
buffer, so a GPU fault yields the previous proof's window sums and a silently wrong proof
with no error anywhere. Status: **open**. Fix is one `submit_and_wait` helper returning
`ProveError`.

**5. `[L]` Metal kernels never clear threadgroup memory.** `ntt.metal:100,137,192` holds a
2^10-element slice of A, B or C, which is a direct linear image of the witness;
`msm.metal:697,1084,1094,1143,1154` likewise. This is the surface of CVE-2023-4969
LeftoverLocals (Trail of Bits, 16 January 2024): local memory readable across processes,
Apple affected, M3 and A17 fixed, M2 not fixed at disclosure. This machine is an M2 Max.
INFERRED, not tested: whether macOS 26.6 patches the M2 family. Status: **open**. Fix is
the vendor's own recommendation, volatile zero stores plus a barrier at kernel exit in
five kernels, with cost in the noise.

**6. `[L]` Witness-dependent MSM cost, and we serialise the measurement.**
`crates/msm/src/lib.rs:187,191` skip zero and one scalars; the survivor count `m` sizes the
window, the digit arrays and the Pippenger decision. Metal reproduces it: `msm.rs:594-608`
builds a witness-derived bitmap and `:788-792` sizes the GPU allocation and dispatch grid
from it. This is the Zcash channel from USENIX Security 2020 (correlation 0.57 over 4,000
Sapling proofs), except we also print `msm_us` at `main.rs:126` and write it to CSV at
`bench.rs:62,96`, so no microarchitectural attack is needed.

Calibrated by measurement on our own `.wtns` files: general scalars are 83.3% for
`tiny_mul`, then 95.9%, 97.2%, 98.2%, 98.2%, 98.2% up to `js_16x16_d32`. So the channel is
narrow on these circuits and enormous on bit-decomposition circuits: almost every witness
entry of the csp suite's keccak256 and sha256 is 0 or 1 (`bench/results/cuda-auto-2026-11-11.md`),
and anon-aadhaar's A has 53 k general scalars beside 273 k ones. The module docs' "over 99%
of witness scalars are 0 or 1" and "about 5.1x" were retracted in `47391b5`: on the joinsplit
ladder the fast path is worth about 1.02x. Pricing constant work (`ae15a9b`) measured what
dropping it costs on each kind: +2.5% on js_16x16_d32, 3.3x on keccak256 and about 4x on
rsa2048 (warm CPU proofs on the M2 Max, `snarkrs-msm`'s `Work::Constant`). The "under 2%"
held for the dense circuits only.

Status: **documented, not mitigated** (commit `e04b9af` added the threat-model note to
`snarkrs-msm`). The timing channel is an accepted risk. Serialising `msm_us` into artifacts an
operator might publish is **open** and is the cheap half of the fix.

### Medium

**7. `[G]` One unreproduced concurrency failure.**
`backend::tests::one_metal_circuit_proves_concurrently` failed once, then passed 150+
subsequent runs (30 sequential, 45 at 3x concurrency, 60 at 6x, plus cross-process
contention). The panic message was lost. The pool disciplines and the shared-`Plan` path
were eliminated by reading, all being read-only or mutex-guarded with `give` after
`wait_until_completed`. Status (2026-09-27): **reproduced and fixed** in `2e2d06f`. macOS killed one of the proof's
command buffers (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`), which `cb::wait_ok`
reported and the proving path did not retry; 10 of 20 runs failed while the machine was shared.
`compute_h` and the variable MSM batch now retry the whole submission (`cb::with_retry`), and
`a_retried_submission_gives_the_same_proof` pins that a retry is exact. Under a deliberate
three-process overload the GPU hung and recovered, and one unchecked proof came back wrong:
**open**, and `prove`'s self-verify is the guard for that case. Follow-up `7f34c54`: when the retries run
out, or wgpu loses the device, the error is `ProveError::Device`, and `snarkrs groth16 prove`'s fallback
retries it once on the device and then proves on the CPU instead of failing.

The same kill reaches the wgpu backend, and wgpu (30 and 31) does not report it: wgpu-hal's Metal fence
treats an errored command buffer as completed, so the readback held the previous proof's window
sums (29 of 40 CLI proofs wrong under load). Since `4ce2c96` every wgpu submission ends with a
token written by its last dispatch, and a readback without it is refused, retried up to four
times, then reported as `ProveError::Device`.

Metal: a command buffer's `Completed` status is not proof that its dispatches ran. After a GPU
hang and recovery on the M2 Max the driver returned `Completed` with a nil error for buffers none
of whose encoders executed (3 in 300 during one episode). Every proving submission now ends with
a completion token checked by the host (`cb::Seal`, `bec5863`), the same defence snarkrs-wgpu has.
Most of the "wrong with token present" results reported during recovery episodes were retry
exhaustion misread: the audit's panics are `compute_h`'s error after four attempts in one
episode. Over 8,574 concurrent results beside metal and wgpu proof loops, through two hang and
recovery episodes, every H word and every MSM point that came back Ok matched the CPU
(`643775f`, `examples/h_probe.rs`). One earlier A MSM did come back wrong as a valid curve point
during a recovery; no token or range check can see that, `prove`'s self-verify is the guard, and
`prove_unchecked` on Metal stays exposed. Since `643775f` an H word outside the field or an MSM
sum off the curve is a `ProveError::Device` and the attempt is re-run (0.3 ms per proof at 2^18,
1.7 ms at 2^22).
Ceremony operations have no self-verify, so before `8323d31` a wrong readback under a good token
was published: an injected one (`Fault::WrongStore`, `490a0f1`) escaped into the output of 7 of 8
Metal ceremony operations. Every ceremony readback is now range-checked, held to the curve, and
one point per chunk (one thread per FFT piece) is recomputed on the host; a mismatch is a
`ProveError::Device` and the submission is re-run. The soak `tests/recovery_metal.rs` retries
every injected fault on all eight operations (+0 to 3.2% at power 16). CUDA has one ceremony
seam, the group FFT behind `ptau prepare` (key scaling and the ceremony MSMs have no CUDA
kernels). Since `0a44213` its readbacks are range-checked and held to the curve, and one thread
per pass is recomputed on the host from a device-side log, so the loop stays free of
synchronizes; a mismatch re-runs the transform up to eight times and a persistent one fails
`ptau prepare` with the staged destination untouched. `tests/recovery_cuda.rs` retries 82 of 82
injected wrong stores at power 10 (+3.3% on prepare phase2 at power 16 on a Tesla T4). CUDA
driver faults are still not retried.

Since `2a2babe` the wgpu MSM batch is several submissions of about 300 ms, each sealed and
retried alone up to eight times: under two other proof loops 0 of 60 CLI proofs gave up, against
12 of 60 before. All three CLI proofs whose stage 0 to 4 submission was really aborted and then
retried verified wrong with every token present; `prove`'s self-verify caught all three. Root
cause (`ffc790f`): wgpu flushes queued `write_buffer` copies in a blit command buffer at the head
of the next submission, so a fresh process's first proof carried the whole key ahead of its
pass; a kill inside that blit lost the key, and the retry re-uploaded only the witness. The key
now lands in a sealed submission of its own inside `prepare` and is uploaded again when refused,
and a refused MSM submission re-queues its own uploads. Over 1,200 fresh circuits under load the
fixed backend re-uploaded 7 refused keys and produced no wrong proof; a retry cut short at any
dispatch of any submission is exact by test (`CUT_NEXT`, and `inject::arm_cut` on Metal,
`ee4ced5`). Metal fills every buffer by memcpy into Shared storage and has no blits, so it is
not exposed to this. CUDA device faults (ECC, watchdog, kernel exceptions, out of
memory) take the same path since `23354b9`, untested on an NVIDIA GPU; a sticky CUDA error
leaves the context unusable, so it is `FaultKind::Sticky`, no retry on the GPU is made, and the
proof goes straight to the CPU.

**8. `[S]` `proof.json` has no canonical encoding, and our two JSON readers disagree.**
`json.rs:130-146` and `:156-169` accept any nonzero Jacobian `z` and normalise, so there
are about 2^254 accepted encodings of every proof before any group-level malleability.
VERIFIED: five random `z` gave five distinct accepted encodings of one point. Worse, when
`z == 0` the reader returns at `json.rs:134-135` and `:159-160` **before** parsing `x` and
`y`, so `["<p>","<p>","0"]` and even `[{"lol":1},[1,2,3],"0"]` are accepted. Our own vkey
reader forbids exactly this (`crates/formats/src/lib.rs:418,447` require `z` to be 1 or `[1,0]`).
Status: **open**. Fix: parse `x` and `y` before the zero test, require `z == 1` and
`z == [1,0]`, delete the now-dead Jacobian branch.

**9. `[S]` `verify()` performs no validation; every check lives in the CLI.**
`verify.rs:19-36` with `Proof`'s fields `pub` at `lib.rs:49-53`. VERIFIED by reading
`ark-ec-0.5.0/src/pairing.rs:104-109`: `multi_pairing` validates nothing. Any non-CLI
caller (library, FFI, fuzz harness, `ark-serialize` with `Validate::No`) gets an
unvalidated verifier. Off-curve and off-subgroup inputs happen to return `false` today,
but that is a BN254 accident, not an API guarantee, and the AGM soundness argument stops
applying once an off-subgroup element reaches the Miller loop. Status: **documented**
(commit `e04b9af`), **code fix open**. Validating at the top of `verify` costs about 100
microseconds against a 1 to 2 millisecond pairing.

**10. `[I]` `read_coefficients` reads the mmap twice, and pass 2 omits the range check.**
Pass 1 checks `constraint < domain_size` at `lib.rs:257-263`; pass 2 indexes
`cursor[m][constraint]` at `lib.rs:292` without rechecking. CONFIRMED with a live race
against the 94 MB key: 4 of 6 trials gave `rc=134` (SIGABRT) with
`index out of bounds: the len is 262145 but the index is 4294967295`, and `262145` is
`domain_size + 1`, which pins the panic to line 292. The quiet variant, an in-range flip
between passes, corrupts the CSR with no bounds check firing and no error. Status:
**open**. Fix: decode section 4 once into owned storage.

**11. `[I]`, `[S]` Field coordinates from the binary path are never range-checked.**
`binfile.rs:185-187` and `:202-204` are `new_unchecked`; only `fr_normal` for `.wtns`
checks. CONFIRMED: `alpha_g1` stored as `x + k*q`, `y + k*q` loads, passes `check_g1` and
**verifies OK** for k = 1, 2, 3 (k = 4 fails), so every coordinate has at least three
alternate byte encodings and hash-based key pinning is defeated. Also path-dependent: the
same `+q` on `a_query[0]` verifies while on `h_query[0]` it yields an off-curve `pi_c`
(mechanism inferred, not confirmed). Status: **open**. Fix is a comparison against
`MODULUS`, not `from_bigint`, since the stored value is already Montgomery.

**12. `[I]` SIGBUS on concurrent truncation of a mapped key, and it is not catchable.**
CONFIRMED against our binary: truncating at 0.02 s and 0.05 s gives `rc=138`, silently;
at 0.10 s and 0.20 s the load has finished and `rc=0`. Status: **accepted risk**, which is
the standard and unavoidable mmap caveat. Two properties keep the window to the duration of
`load()` and must be protected as invariants: `BinFile` is a local in `lib.rs:101` with
every section copied to owned `Vec`s, and no decoder ever forms a pointer into the mapping.
The mitigation is a README line about who may write the key file.

**13. `[L]` `n_public` is trusted from the `.zkey` and decides what we publish.**
`main.rs:92` reads it, `main.rs:116` writes `&w[1..=n_public]` to `public.json`. The only
validation is `n_vars >= n_public + 1`, so `n_public = n_vars - 1` publishes the entire
private witness to a file the user believes is public. The resulting proof would fail
against the honest vkey, but the values are already on disk by then. Status: **open**.
Fix: cross-check `ic.len() == n_public + 1` against an optional `--vkey`, and hard-error
when `n_public + 1 == n_vars`.

**14. `[L]` Metal scratch pools retain the previous proof's witness.**
`stages.rs:323-331,339,460-474,820-826` and `msm.rs:435-473`; the comment at
`msm.rs:980-981` already admits it. Everything is `StorageModeShared`, so these are host
pages rather than discrete VRAM, which makes this an un-zeroed-heap problem: it matters for
a resident proving service, not for a CLI that exits. Status: **open**. Fix: memset in
`Drop` and `Pool::give`, which preserves the first-touch page-fault rationale the pool
exists for and costs about 1 ms at 2^18. The CPU had the same leak through the heap: the
IFMA NTT's scratch is zeroed by the kernels as they store it back (`b56b776`, `e6bbdd0`,
`be590f3`), and the MSMs' buckets, rounds, running sums and scans wipe themselves as they
drop (`0e580d9`, about 0 to 2% of a proof on the c7i). `BucketFill`, the scalar BLS12-381
fill in `crates/field`, still frees its buckets as they are.

**15. `[G]` Two bucket-clearing couplings that are correct only by accident.**
`msm_clear_impl` clears only `zz` (`msm.metal:864`), correct today solely because every
consumer tests `zz` first; three of four coordinates hold the previous proof's live points.
And the `G16_METAL_MSM_LEGACY_ACC=1` path dispatches no clear at all (`msm.rs:970-979`),
correct only because `msm_accumulate_impl` writes every row unconditionally
(`msm.metal:797`). Either invariant is one plausible optimisation away from a wrong point.
Status: **open**. Fix: dispatch the clear on both paths and pin the `zz`-first contract with
a test.

**16. `[G]` No test targets the exceptional addition cases.** The unit tests build bases as
successive generator multiples (`msm.rs:1213-1216`), so `P == Q`, `P == -Q` and a base at
infinity never reach `pt_madd` on purpose. They are hit incidentally by the artifact tests,
but bucket order comes from a nondeterministic scatter cursor (`msm.metal:755`), so
incidental coverage is not stable run to run, and the only all-artifact sweep
(`five_msms_match_cpu_on_every_artifact`, `msm.rs:1708`) is `#[ignore]`d. These guards are
the single most important correctness property in the backend. Status: **open**. This is
also the CUDA port's acceptance test.

### Low

17. `[I]` No `TWO_ADICITY` bound at parse time, so `2^29` costs 8.6 GB before `Domain::new`
    refuses it. Closed by finding 2's fix. **Open.**
18. `[I]` `Vec::with_capacity(n_sections)` reserves up to 103 GB of address space, measured
    at 6.6 MB RSS and 0.00 s. **Accepted risk** on 64-bit, one line to cap.
19. `[I]` `expect_records` uses unchecked `n * stride` and `binfile.rs:83` truncates `u64 as
    usize`. 32-bit only, not exploitable on any target we build. **Accepted risk**, written
    down so the assumption is explicit.
20. `[I]` Section 10 (phase-2 contributions) is never read, so zkey provenance is unchecked
    and `vkey.json` derived from the same zkey is circular. **Accepted risk**: the only
    non-circular check is `snarkjs zkey verify <r1cs> <ptau> <zkey>`, which is an operator
    obligation and belongs in the README.
21. `[S]` Infinity in a proof degrades the 4-pair check into a 3-pair one rather than
    failing (`ark-ec` drops zero pairs at `bn/mod.rs:55-65`). VERIFIED not exploitable:
    `A`, `B`, `C` and all-infinity each return `false`, and forging the degraded equation
    needs `alpha*beta/delta` in G1, which the CRS does not publish. **Open**, cheap to make
    structural instead of arithmetic.
22. `[S]` A degenerate `VerifyingKey` (all four pairs containing a zero element) makes
    `verify` accept everything, because the empty product is `Fq12::one()`. VERIFIED with a
    hand-built key. Unreachable through both shipped loaders, reachable because the fields
    are `pub`. **Open.**
23. `[S]` `aggregate_public` panics on an empty `ic` (`verify.rs:42` then `:50`). VERIFIED.
    Unreachable through both loaders, reachable for a library caller. **Open.**
24. `[S]` `multi_pairing` unwraps a fallible final exponentiation. INFERRED, never reached
    in a probe. Closed for free by finding 9. **Open.**
25. `[L]` No memory hygiene anywhere: grep for `zeroize|mlock|madvise|memset_s|
    explicit_bzero|setrlimit|RLIMIT_CORE|prctl` across `crates/` returns nothing, and
    `Cargo.toml:53` sets `panic = "abort"`, so a panic core-dumps the witness with no `Drop`
    running. The `.wtns` is mmap'd **and** copied to a `Vec<Fr>`, so it exists twice.
    **Open**, with the honest caveat that the on-disk `.wtns` is the larger leak and no
    in-memory fix touches it. Since `159c672` the witness images are scrubbed and `prove`
    writes no core file; the CPU's NTT scratch (`b56b776`, `e6bbdd0`, `be590f3`) and MSM
    scratch (`0e580d9`) are zeroed before they are reused or freed, except the scalar
    BLS12-381 fill's (finding 14).
26. `[L]` `prove_with_blinders` is unrestricted public API (`prove.rs:26`). Nothing in the
    binary reaches it. Gating it is only half a fix: `CryptoRng` constrains the algorithm
    and never the seed, so `StdRng::from_seed([0;32])` reaches deterministic blinders
    through the safe entry point, which is exactly what our own tests do. **Open.**
27. `[G]` Four latent-fragility items: the spill tag is published before the spill point
    (safe only while the phases are separate dispatches), `f_neg(sentinel) == sentinel` is
    load-bearing and undocumented, pooled buffers are never scrubbed (this is finding 14
    seen from the GPU side), and the `stages.rs` scratch pool is uncapped. **Open.**
28. Design gap, not a defect: `prove`, `compute_h` and `msms` accept an in-memory witness
    with `w[0] != 1` and do the full NTT and MSM work before the caller discovers the proof
    is useless. The guard exists only in `Witness::load`, so an FFI or in-process integrator
    gets no protection. The proof does not verify either way, which is the property that
    matters. **Open**, one line in `CpuCircuit::check_witness`.

## What was cleared

These were suspected, checked, and are fine. Listed so nobody re-audits them.

**Blinder sampling is correct and better than the references.** VERIFIED by reading
`ark-ff-0.5.0/src/fields/models/fp/mod.rs:521-547`: masked rejection sampling, **exactly**
uniform on `[0, p)`, which is what keeps Groth16's zero knowledge perfect rather than
statistical. rapidsnark confines its blinders to `[0, 2^248)`; ours does not. `r = 0` and
`r = s` each happen with probability `2^-254` and neither should be rejected, because
rejecting would break the uniformity that the ZK proof depends on. Two independent draws
off the same stream, so no reuse.

**`thread_rng` is a CSPRNG here**, VERIFIED by reading the resolved dependencies rather
than the docs: `Cargo.lock` pins rand 0.8.8, `ark_std::rand` is `pub use rand`, the core is
`ChaCha12Core` reseeded from `OsRng` every 64 KiB, `impl CryptoRng for ThreadRng` is
present, and fork protection is real via `libc::pthread_atfork`. The feature wiring fails
to compile rather than silently downgrading. The one hand-rolled RNG in the tree
(`crates/msm/tests/field_cpu_throughput.rs:41`) does not implement `CryptoRng`.

**No RNG reuse in the bench loops.** `bench.rs:163,211` take one `thread_rng()` outside the
rep loop and pass `&mut rng`, which is the correct pattern because `ThreadRng` is an `Rc`
handle onto one thread-local stream. Empirically confirmed: three CLI runs on the same
witness gave three distinct proofs with identical `public.json`.

**No witness data in any error, log, or `Debug` impl.** VERIFIED exhaustively over every
`format!` and `#[error]` in all six crates: every message interpolates lengths, indices,
section ids and backend names only. No `Debug` on `HPoly`, `MsmOutputs`, `Witness`,
`ScalarBuf` or `Scratch`. The only non-test prints are names and `u64` counters. This is
cleaner than most provers. The one exception is finding 13.

**The G2 subgroup check is real and works.** A genuine order-10069 twist point was
constructed (confirmed `[10069]T == 0` and `2p - r = 0 mod 10069`), added to a real `pi_b`,
and `read_g2` rejected it at `json.rs:124`. The G1 subgroup call compiles to `true` and
that is correct, since BN254 G1 has cofactor 1; keep the call in case the curve changes.

**Public input handling is exact and stricter than both arkworks and snarkjs.**
`verify.rs:42-49` VERIFIED in both directions. Coordinates at or above the modulus are
rejected rather than reduced (`json.rs:40-42`), which is what defeats the `s + r` public
signal substitution. There is no `q - y` negation bug: `-proof.a` uses arkworks' flag-based
`Neg`. The vkey JSON reader (`crates/formats/src/lib.rs:326-377`) is the strict one, and
`json.rs` should be raised to it rather than the reverse.

**The zkey container layer is genuinely solid.** Every length reaching a slice is
bounds-checked, section lengths use `checked_add`, there is exactly one `unsafe` in the
crate (`Mmap::map`), no `from_raw_parts`, no `transmute`, no `align_to`, and every integer
decode goes through `<[u8;N]>::try_into` so a crafted file cannot produce a misaligned
load. 39 malformed-container mutants all produced clean `Result` errors. **No mutant
produced memory unsafety.** This is a real advantage over rapidsnark, which type-puns
`*(u_int32_t*)(addr + pos)` at file-controlled offsets.

**The Metal bucket accumulation is race-free and the addition-formula guards are
complete.** Exclusive row ownership via a counting sort, not atomics: each row is
contiguous after the scatter, interior runs are privately owned, and boundary runs go to
per-thread spill slots. Atomics touch `uint` counters only. The double-count case was
checked term by term and cannot occur. All three exceptional cases are guarded (operand
identity, accumulator identity, `P == Q` to a doubling and `P == -Q` to zero), infinity is
read from the arkworks flag at the host pack rather than re-derived from coordinates, and
the conditional subtraction is branchless via `select()`. This backend does not have
lambdaworks' bucket race or zkmopro's dropped infinity flag.

**Groth16 malleability is not a bug and the negation case is not either.** A test lane's
first draft asserted that `(-A, -B, C)` must be rejected. It must not:
`e(-A, -B) = e(A, B)`, so this is the `z = -1` instance of rescaling and it is the cheapest
malleability there is, two field negations and no inversion. If a future change makes the
verifier reject it, that change is wrong.

**Structurally inapplicable, so nobody should chase them.** Frozen Heart needs a
Fiat-Shamir transform, and there is none anywhere in `prove.rs` or `verify.rs`; Groth16 is
non-interactive by trusted setup. Biased blinders are not a lattice attack here either:
`r` and `s` appear only in the exponent, so there is no hidden-number problem to build over.

## Zero knowledge: can this prover produce a proof that reveals things?

Yes, under four conditions. One of them is reachable today with an honest CLI invocation.

**On an honest key and an honest witness, the proof itself is fine.** The blinding is
correct, the blinders are uniform on the full scalar field from a CSPRNG, and stage 11 was
checked against the corners where a transcription error would cancel: 42 degenerate
`(r, s)` pairs across six variants all verify, including `r = s` (where the
`- delta_g1 * (r*s)` correction is most likely to be wrong) and `r = s = -1` (where that
cross term flips sign). Two proofs of the same witness differ in all three elements and
both verify. That is the property Groth16 asks for and we have it.

The four ways it breaks:

**1. A hostile `.zkey`. Reachable, confirmed, and invisible.** Finding 1. Zero
`beta_g1`, `delta_g1` and section 6 and the prover produces an unblinded proof that
verifies against the genuine verification key with a bit-identical `pi_a` every run. The
victim sees nothing. This is the one condition that is live today, needs no side channel,
no co-tenant and no library misuse, and it is why finding 1 is the top of the list.

**2. Observation of the proving process. Reachable given an observer.** Finding 6. Running
time, allocation size and GPU dispatch geometry are all functions of witness sparsity, and
we print the measurement. Zero knowledge is a property of the proof, not of the process
that produced it, and this prover is not constant time with respect to the witness. On a
shared or profiled machine that is a real channel, and it is worst on exactly the
bit-decomposition circuits the optimisation exists for.

**3. Residual data. Reachable for a resident service, not for the CLI.** Findings 5 and 14.
Pooled Metal buffers keep the previous proof's witness, its three domain vectors and both
copies of H in host-visible memory until a same-sized proof overwrites them, and threadgroup
memory is never cleared, which is the LeftoverLocals surface on an unpatched M2. The CLI
exits, so this is a service problem. There is also no `mlock`, no zeroing, and
`panic = "abort"` core-dumps the lot.

**4. Library misuse. Reachable for an integrator, not through our binary.** Findings 26 and
13. `prove_with_blinders` is public, and gating it does not close the hole because a seeded
`StdRng` satisfies `CryptoRng` and reaches the same place through the safe entry point.
Separately, `n_public` is trusted from the key, so a mismatched key writes private witness
values into `public.json`.

No correctness test can catch a broken stage 10. `prove.rs:355`
(`zero_blinders_still_verify`) asserts the opposite by design, and it is right to: a proof
with `r = s = 0` verifies under our verifier, under snarkjs and under rapidsnark. A ZK
break is silent by construction, which is why it gets audited rather than tested.

## Groth16 malleability

A Groth16 proof is not an identity, and this crate cannot make it one.

Anyone holding a valid `(A, B, C)` can produce a different, equally valid proof of the same
statement without knowing the witness. Pick any nonzero `z` in `Fr` and take
`(A z^-1, B z, C)`: by bilinearity `e(A z^-1, B z) = e(A, B)`, and the right side of the
pairing check never mentions `A` or `B`. VERIFIED on the real `js_2x2_d16` artifact,
accepted 10 out of 10, along with the full re-randomisation
`A' = z1^-1 A`, `B' = z1 B + z1 z2 [delta]_2`, `C' = C + z2 A`, which moves all three
elements and was also accepted 10 out of 10. Groth16 is weakly simulation-extractable
(randomisable, statement-non-malleable) and never strongly SE; see Baghery, Kohlweiss, Siim
and Volkhov, eprint 2020/811.

The encoding layer adds more non-uniqueness on top: about 2^254 accepted `proof.json` files
per proof today (finding 8). Fixing that reduces the encodings but does not touch the group
level, which is roughly `r` proofs per proof and is irreducible.

**What a downstream consumer must therefore not do.** Never derive an identity from proof
bytes. Concretely, a proof or a hash of one must never be used as a nullifier, a replay
key, a deduplication key, a transaction identity, a commit-reveal binding, an idempotency
token, or a cache key assumed collision-free per statement. Every one of those is defeated
by a single field inversion performed by anyone who has already seen a valid proof.

The canonical identity of a Groth16 proof is `(verifying key, public inputs)`. Anti-replay
belongs inside the public inputs, as a nullifier the circuit computes, or in application
state.

**Do not try to fix this with a uniqueness or canonicalisation check.** The attacker picks
`z`, so such a check only starts rejecting honest proofs. The property is pinned by
`malleated_proof_still_verifies` in `bin/snarkrs/tests/verifier_negative.rs` and
documented on `Proof` and `verify`, precisely so that it reads as intentional rather than as
a bug someone should go and repair.

## A contribution's key in memory

`powersoftau contribute`, `powersoftau challenge contribute`, `zkey contribute` and `zkey bellman
contribute`, on every backend. A beacon's key is public and is not covered.

| what | where it is | after |
|---|---|---|
| 64 OS bytes, digest, hash and ChaCha state, the stream's buffered output | locked stack or pages | zeroed once the key is drawn |
| the text, typed or piped | read a byte at a time into locked pages, echo off | zeroed when the command ends |
| tau, alpha, beta, delta, `1/delta`, the running power | locked pages, `Secret` and `Powers` | zeroed after the last section |
| per-point scalars, their split and digits, table entries read, partial sums, denominators and the inversion's products | locked pages, `SecretState` | zeroed a batch |
| what the compiler spills, moves or leaves of any of these | the stacks of the contribution's own threads, locked whole | zeroed when the threads have ended |
| Metal: scalars, split, projective results | locked pages the device works on in place | zeroed a piece |
| CUDA: split, projective results | the driver's page-locked memory, and the device's | zeroed a slab |

The pages are `secmem`'s (`crates/field/src/secmem.rs`): their own mappings, `mlock`ed or
`VirtualLock`ed, out of core dumps (Linux) and forked children, zeroed by volatile writes before
they are unlocked. The code that opens files, hashes, writes and reports progress runs on other
threads and is never handed a scalar. The tables a Metal ladder keeps on the device between its
dispatches are the input points' odd multiples, public, in ordinary shared memory.
`crates/ceremony/tests/secret_memory.rs` runs each
contribution in a process of its own and searches its writable memory for eight consecutive bytes of
any scalar, seed or text: during the run every copy has to be in a wired page, and after it, a
refusal or a panic there may be none.

New code on this path keeps to four rules. A scalar, or anything computed from one, is touched
inside `Custody::run` and nowhere else. Its heap is `secmem::Locked`, and its threads are the
session's or `secmem::pool`'s. Nothing larger than a pointer is returned from there, nor boxed or
queued there with an empty `Result` or `Option` in it: a move copies the hole, which is old stack.
A new engine says what it locks in `KeyScale::secret_bytes`.

If a lock fails the command line refuses before it asks for a text, unless the machine has no swap
or `--allow-swap` is given. The library goes on and reports it (`ceremony::memory::SecretMemory`),
unless told otherwise. INT, TERM, HUP and QUIT zero all of the pages, remove the unfinished output
and end the process; so does a panic, which aborts in the shipped build. A terminal or a disk that
does not answer holds that up for a second at most. KILL and a power cut run
nothing: what was locked was never on disk.

Not covered:

- Registers, and the kernel's copies of them; the kernel's own buffers of a terminal or a pipe.
- A hibernation or sleep image, which is all of RAM, locked or not. Do not let the machine sleep.
- A text given with `-e`: it is in the process's arguments, which it says. In Node, V8's string. On
  Windows, std's buffer of the console.
- The GPU: its registers and thread memory, the Metal driver's and CUDA's own allocations, a device
  that fails in the middle of a slab and takes no more commands.
- A browser cannot lock memory. `@snarkrs/web` zeroes the module's whole memory after each call.
- A library caller that uses `create_ptau_key` or `create_delta_key` itself, whose stack is its own;
  `Secret` and `CeremonyRng` keep their values in locked pages, and the arithmetic on them does not.
- Whoever can read the process while it runs: root, or a debugger where the system allows one.

## What we deliberately do not defend against

**The trusted setup.** Groth16 needs a per-circuit ceremony, and anyone holding the toxic
waste can forge proofs for any statement. This prover consumes the ceremony's output and
has no way to check it. Not our boundary.

**A malicious `.zkey`, by default.** We read the key as trusted input. Only the O(1) points
are validated (six header points plus `ic`); the query sections, which are millions of
points, are not, because a subgroup check each would dominate key load. That is a
performance decision and it is written down at `lib.rs:153-157`. It is also the boundary
findings 1, 3 and 11 sit on, and the boundary moves the moment the key and the witness have
different owners, which is exactly proving-as-a-service. The operator's obligation, which
belongs in the top-level README, is `snarkjs zkey verify <r1cs> <ptau> <zkey>`. That is the
only non-circular check: `snarkjs zkey export verificationkey` derives the vkey from the
zkey, so "it verifies against my vkey" proves nothing about an untrusted key. Findings 1
and 2 are still worth fixing because both are O(1) and both close a silent path.

**Concurrent mutation of a mapped key file.** SIGBUS is unavoidable while mmap is used, and
mmap is the right call for a 100 MB to multi-GB key. The window is the duration of
`load()`, which is milliseconds, and it stays that way only while `ProvingKey` owns every
byte. The mitigation is operational: the key must not be writable by anyone else while it
is being loaded.

**A compromised host.** If an attacker can read our process memory, attach a debugger, read
swap, or collect a core dump, they have the witness, and nothing in a prover changes that.
The findings under residual data are about narrowing the window for a *resident service*,
not about defending a lost host.

**The `.wtns` file on disk.** It is the witness, in the clear, written by whoever generated
it. No amount of in-memory hygiene touches it. We should say so rather than imply the
prover protects the witness.

**Constant-time proving.** We keep the zero and one MSM fast path, as every production
Groth16 prover does. Finding 6 is therefore an accepted risk with a documented threat model
rather than an open bug, and a deployment where an attacker can time the prover must treat
that as part of its own threat model. `--constant-work` narrows the channel and does not
close it: the residual risks of the 2026-12-21 audit give the gaps still measured.

**Witness generation.** Stage -1 is circom's, runs outside this codebase, and has
data-dependent control flow by construction.
