# Groth16 speed test

One page, one button. It downloads real proving keys from the artifact bucket smallest-first,
proves each circuit on the GPU through `crates/wgpu` compiled to wasm, proves the same
circuit with snarkjs, makes each prover verify the other's proof, and shows the ratio.

    npm install
    npm run wasm      # builds crates/web into static/pkg, and its BLS12-381 package beside it
    npm run dev       # http://localhost:5173

`npm run build` writes a fully static `build/` directory. There is no server side.

`?trace=1` needs the trace exports, which the shipped packages leave out: a trace runs at
public blinders and reveals the witness to anyone who can guess it. Build them in with
`G16_WASM_DEBUG_TRACE=1 npm run wasm` for debugging only; `npm run deploy` refuses that build.

The constant-work control is opt-in; variable work remains the default. It fixes
scalar-dependent MSM sizing and removes zero/one fast paths, not all witness-dependent
GPU work. Constant-work is not constant-time. Results retain the mode used for the run,
not a later control setting. Browser proving does not automatically fall back to CPU.
See the [backend matrix and validation scope](../BACKENDS.md).

## The bucket needs a CORS rule

Every proving key is fetched cross-origin from `gpu-snark-bench`, so the bucket has to
say browsers may read it. Without the rule the deployed site fails at the first fetch with an
opaque CORS error, while `curl` on the same URL works fine, which is a confusing half hour.

    aws s3api put-bucket-cors --bucket gpu-snark-bench \
      --cors-configuration file://s3-cors.json

Dev does not need it: `vite.config.ts` proxies `/s3/*` to the bucket, so a checkout with no
AWS access still runs the whole benchmark. That proxy is dev-only by design, and it is also
why "works locally" is not evidence the rule is in place.

## What is measured, and what is deliberately not

Both provers get the identical `circuit.zkey` and `circuit.wtns`, already in memory. Nothing
fetches inside a timed call: hand `fastfile.readExisting` a URL string and snarkjs will fetch
inside `prove()`, and the row becomes a bandwidth measurement wearing a prover's name.

Each number is the **median** of the timed reps after a warm-up, never the mean, because the
mean of a run that contained a garbage collection is a number about the garbage collector.

snarkjs has no `prepare()`. It re-reads zkey sections 4 through 9 inside every `prove()`, so
its one number is both its cold and its warm one. Ours is warm, and the upload it warms up
with is shown as its own **GPU upload** column rather than folded into the proof. Comparing a
warm number of ours against snarkjs' only number without saying so is the exact vendor-chart
dishonesty this page exists to avoid.

Excluded from both sides, on purpose: witness generation (stage -1, CPU-only forever, and
neither prover can act on it), fetching, and the page-lifetime costs each prover pays once
(our wasm module and adapter; snarkjs building its BN254 module with wasmbuilder and
compiling it again inside every worker it spawns).

A rep that spans a hidden tab is discarded. Chrome throttles timers to 1 Hz in a hidden tab
and to 1/min after five minutes: that does not slow the wasm, but it moves the clock the wasm
is measured against.

The snarkjs worker count is read back from `curve.tm.concurrency` after a prove and refused
if it is 1 on a multi-core machine. A bundler that resolves snarkjs' `node` export condition
gives a silently single-threaded prover and a completely fake speedup for us. That is why
`static/vendor/snarkjs.min.js` is the vendored UMD bundle loaded by a `<script>` tag
(snarkjs 0.7.6, sha256 `3f61bbd9ac0a10173902eaef65b510fa4e9a2c057f759c7f18a6d0446b20fd06`)
rather than an npm import.

snarkjs is not "pure JS", whatever its reputation: `snarkjs -> ffjavascript -> wasmcurves` is
hand-written WebAssembly BN254 arithmetic spread across `navigator.hardwareConcurrency`
workers. It is a genuine multi-threaded wasm baseline, not a strawman.

## Circuits

Historical measurements on an M2 Max in Chrome 152, warm, three untimed warm-ups then five
timed reps, every proof cross-verified in both directions. These are the numbers baked into
the estimator as its reference, not current backend conformance evidence.

| circuit | constraints | key | snarkjs | WebGPU | GPU upload | |
|---|---:|---:|---:|---:|---:|---:|
| Railgun 1x1 | 20,135 | 10 MB | 660 ms | 347 ms | 13 ms | 1.9x |
| Tornado Cash | 28,275 | 15 MB | 1.05 s | 329 ms | 11 ms | 3.2x |
| SHA-256 | 59,281 | 34 MB | 910 ms | 145 ms | 24 ms | 6.3x |
| Railgun 13x1 | 141,276 | 68 MB | 4.13 s | 939 ms | 41 ms | 4.4x |
| RSA-2048 | 190,945 | 104 MB | 3.63 s | 488 ms | 44 ms | 7.4x |
| Keccak-256 | 239,176 | 108 MB | 3.07 s | 261 ms | 42 ms | 12x |
| Anon Aadhaar | 1,115,080 | 631 MB | 22.5 s | 1712 ms | n/a | 13.1x |

Median ratio 5.3x over the first six. Anon Aadhaar's upload was not recorded on the run that
produced its proving numbers, hence the gap in that column.

Read the table before trusting constraint count as a proxy for cost: it is not even monotonic.
Tornado has less than half of SHA-256's constraints and is slower on both provers, Railgun
13x1 is smaller than RSA on both counts and slower than it on both provers, and Keccak is
1.25x RSA's constraint count and proves in 53% of the time on our side. Cost tracks non-zero
entries in the A/B/C matrices rather than rows of them, and on our side the MSM additionally
skips zero digits, so a bit-valued witness leaves most high windows empty. That is why the
estimator keys its reference by circuit instead of fitting a curve.

Railgun 1x1 is only 1.9x in this table, but SHA-256 and Keccak-256 are both below 330 ms.
The table does not establish an absolute per-proof latency floor.

Anon Aadhaar remains a capacity-sensitive row. Chunked G1/G2 base bindings are now
implemented, so a full base vector need not fit in one storage binding. That does not
remove limits on other buffers, bindings or total memory, or establish that this circuit
fits every Floor device. The page checks capacity and reports skipped rows; a refusal is
not a proof-success result. Current bounded Floor/Auto evidence is in the
[backend matrix](../BACKENDS.md#evidence).

The limits it asks for are narrower than they look. `auto`, the default, takes the floor for
everything that shapes a kernel and the adapter's own number only for the two limits that
decide how much fits, so a device with 32 KiB of workgroup storage still runs the 16 KiB
kernels the floor guarantees and the numbers stay comparable across machines. Historically
measured back to back on an M2 Max, `auto` and `raised` were within noise (1778 ms against
1789 ms); that observation is not a guarantee for other hardware. If Auto device creation
is refused, it can retry with Floor limits and reports the reason. This is a WebGPU limits
fallback, not CPU proving.

The curve picker under the button chooses the ladder: BLS12-381 (the default: Tornado Cash,
SHA-256, RSA-2048 and Keccak-256 compiled for BLS12-381, then the synthetic `js_16x16_d32`) or
BN254 (the deployed circuits); `?curve=bn254` starts on BN254. BLS12-381 Anon Aadhaar, an
897 MB key, runs only when `?circuits=bls12381/anon-aadhaar` names it.
`?circuits=tornado,sha256` picks a subset from either curve and hides the picker, `?reps=5`
changes the rep count, `?warmup=N` the number of untimed reps before it, and
`?profile=floor|raised|auto` overrides the limits profile described above.

## Your own key

The section under the table proves with files the visitor picks: a `.zkey`, a `.wtns` and
optionally `verification_key.json`, on either curve. The files are read in the tab, by the page
and its worker, and never sent anywhere. The run is a one-row run of the same code as the
catalogue's (`src/lib/runner.svelte.ts`), so the warm-ups, the medians, snarkjs beside it and
both verifiers are the same, and it leaves the catalogue's rows and headline alone. Without a
verification key, snarkjs takes one out of the zkey; a given one has to equal it.

`src/lib/own.ts` reads only the headers when a file is picked and refuses a file of another kind,
a PLONK or FFLONK key, another curve, a witness for another curve or of another length, a key
over 2 GB and a circuit over the device's binding limit. A witness of the right length that does
not satisfy the circuit is found by proving; snarkjs then proves once from the same files, so
that a bad witness is not reported as a bad prover or the other way round.

`npm run test:own-key -- --bn254 <artifact dir> --bls12381 <artifact dir>` drives all of this in
Chrome, downloads and refusals included.

## Estimates

The ETA has to guess at two things and guesses at them differently. **Download** is measured:
the estimator starts at a pessimistic 12 Mbit/s and is overwritten by observed throughput
within the first second of the first fetch. **Proving** is interpolated from a real measured
curve (this prover and snarkjs 0.7.6, Chrome 152, M2 Max, median of 15 reps) and then
rescaled by the first real measurement
taken on the machine actually running. Until that lands, the page says the estimate is not
from this machine.

Constraint count does not fully determine proving time, which is why the estimate is a
starting point rather than a prediction: Keccak-256 has 1.7x the wires of a synthetic circuit
that takes three times as long, because the MSM skips zero digits and a bit-valued witness
leaves most high windows empty.

## Mobile probes

`/dbg/reduce.html?auto=1&report=1` compares the direct and folded G2 reduce spellings.
The dev server prints the report, including the browser's user agent and secure-context
status. `MATCH` means byte-equal readbacks, not a CPU arithmetic check or a verified proof.
`DIFFER` means unequal readbacks, `LOST` means observed device loss, `ERROR` means setup,
compilation or dispatch failed, and `UNAVAILABLE` means no WebGPU or no adapter, with no
kernels tested. The probe destroys its device after each run.

`npm run test:probes` checks those reporting paths with mocked WebGPU in Node. It does not
run shaders and is not evidence of iPhone or Android correctness. Real-device runs still
need the generated shader beside the HTML and an HTTPS origin the phone can reach.

## Deploying

    npm run deploy        # build-wasm.sh, then vercel deploy --prod

**Deploy from a machine, not from a git push.** `static/pkg` is gitignored and building it
needs the Rust toolchain, wasm-pack and binaryen, none of which exist in Vercel's build
image. A git-linked project would clone a checkout with no prover in it, run `vite build`
successfully, and serve a page that 404s on `snarkrs_web_bg.wasm` at `init()`. Nothing in the
build would go red. `.vercelignore` is what keeps `static/pkg` in the CLI's upload, and it
replaces `.gitignore` rather than adding to it, which is the only reason the wasm travels.

If push-to-deploy is ever wanted, the fork is: commit `static/pkg` (2 MB of binary that then
has to be kept in step by hand), or install rustup and wasm-pack in the Vercel build
(several minutes per deploy, and the root directory has to be allowed to read the crates
above it). Neither is worth it for a page that is deployed when a number changes.

WebGPU needs a secure context: HTTPS in production, with `localhost` and `127.0.0.1` exempt.
Feature-detect `navigator.gpu` **and** null-check the adapter: browsers with the property
and a blocklisted driver can hand back null. Browser version or API presence alone does
not establish proof compatibility. The current smoke covers desktop Floor Chrome 154,
both work modes, not phones, Safari or production assets; BLS12-381 proving has also run
in Safari 27.2 and on two iPhones. See
[executed evidence and its provenance limits](../BACKENDS.md#evidence).

`.wasm` must be served as `application/wasm` or `WebAssembly.instantiateStreaming` refuses it.
`static/_headers` covers Netlify and Cloudflare Pages, `vercel.json` covers Vercel.

Both files in `static/pkg` have names that never change and both are served immutable for a
year, so the URLs carry the wasm's content hash as `?v=`. Without it a returning visitor is
pinned to whichever prover they downloaded first while the page around it moves on, and the
symptom is new page code calling an export the cached glue has never heard of. Revalidating
instead would fix the next visitor and not that one: `immutable` means a reload does not even
ask. `scripts/build-wasm.sh` stamps the hash into `src/lib/pkg-version.ts`, which is generated
and gitignored, so building the page without building the prover fails rather than ships.
The BLS12-381 package in `static/pkg/bls12381`, which the worker fetches only when a
BLS12-381 key arrives, carries a hash of its own the same way.
