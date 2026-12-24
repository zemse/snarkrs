# gpu snark: g16

- Snarkjs compatible .zkey and .wtns format
- CPU (pure rust)
- Apple Metal
- NVIDIA CUDA
- WebGPU ([demo](https://gpu-snark.vercel.app/))
- BN254 and BLS12-381 support
- Backends behind a rust feature flags
- Library support

[Backend support and validation](BACKENDS.md) covers work modes, ceremony capabilities,
failure policies and the hardware actually tested.

## benchmarks

### apple-m2-max

> note: our CPU benchmarks appear faster than rapidsnark (CPU only) on apple silicon

**proving (warm)**:

<table>
<thead>
<tr><th rowspan="2">program</th><th rowspan="2">curve</th><th rowspan="2" align="right">constraints</th><th>GPU</th><th colspan="3">CPU</th></tr>
<tr><th align="right">g16 metal (ms)</th><th align="right">g16 cpu (ms)</th><th align="right">rapidsnark (ms)</th><th align="right">snarkjs, cold (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">12.2</td><td align="right">30.2</td><td align="right">74.0</td><td align="right">881.1</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">15.2</td><td align="right">46.7</td><td align="right">121.9</td><td align="right">1268.8</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">9.7</td><td align="right">25.6</td><td align="right">72.4</td><td align="right">1148.4</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">34.2</td><td align="right">123.6</td><td align="right">422.7</td><td align="right">4362.3</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">28.5</td><td align="right">93.3</td><td align="right">342.4</td><td align="right">3983.4</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">25.6</td><td align="right">88.5</td><td align="right">287.3</td><td align="right">3404.8</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">153.8</td><td align="right">655.6</td><td align="right">2106.8</td><td align="right">22869.1</td></tr>
</tbody>
</table>

> snarkjs has no warm mode (it re-reads the zkey on every proof), so its column is one fresh
> process per proof; the cold table below compares every prover that way. rapidsnark has no
> BLS12-381. TODO cells are BLS12-381 runs not measured yet.

**proving (cold)**, one fresh process per proof, key parse and GPU upload included:

<table>
<thead>
<tr><th rowspan="2">program</th><th rowspan="2">curve</th><th rowspan="2" align="right">constraints</th><th>GPU</th><th colspan="3">CPU</th></tr>
<tr><th align="right">g16 metal (ms)</th><th align="right">g16 cpu (ms)</th><th align="right">rapidsnark (ms)</th><th align="right">snarkjs (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">71.0</td><td align="right">43.9</td><td align="right">77.4</td><td align="right">881.1</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">78.8</td><td align="right">64.5</td><td align="right">121.7</td><td align="right">1268.8</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">74.4</td><td align="right">44.4</td><td align="right">80.3</td><td align="right">1148.4</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">109.5</td><td align="right">155.9</td><td align="right">435.5</td><td align="right">4362.3</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">110.1</td><td align="right">128.6</td><td align="right">362.3</td><td align="right">3983.4</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">109.7</td><td align="right">122.6</td><td align="right">307.5</td><td align="right">3404.8</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">389.6</td><td align="right">794.3</td><td align="right">2172.6</td><td align="right">22869.1</td></tr>
</tbody>
</table>

> at `1ddce2f9` on 2026-12-24, `run-benchmark.sh --reps 10`, with the contention guard's
> baseline at 36% of a core. rapidsnark did not change and reproduced its `7e1ec06b` record
> within 2%. The `7e1ec06b` binary, interleaved with `1ddce2f9` over seven rounds of 10 warm
> proofs (most started with 1 to 2 cores' worth of other work), was within 2.1% on every cpu
> cell and within 1.7% on every metal cell but `railgun-01x01` (12.2 against 11.5), so 0.3.0
> is neither faster nor slower here.

**proving (warm), BLS12-381 against BN254** on the same circuits, the synthetic `js_*`
ladder built for each curve:

| program        | constraints | BLS12-381 metal (ms) | BLS12-381 cpu (ms) | BN254 metal (ms) | BN254 cpu (ms) |
| -------------- | ----------: | -------------------: | -----------------: | ---------------: | -------------: |
| `js_2x2_d16`   |      10,153 |                 19.7 |               34.0 |              9.5 |           18.3 |
| `js_8x8_d32`   |      70,357 |                 47.0 |              145.6 |             29.8 |           75.1 |
| `js_16x16_d32` |     140,261 |                 75.1 |              255.0 |             37.2 |          133.8 |

> `snarkrs bench --mode warm` on 2026-12-24 at `1ddce2f9`. BLS12-381 is medians of six
> rounds of 15 verified proofs interleaved with the `7e1ec06b` binary, which was within 1% on
> every BLS12-381 cell; most rounds started with 1 to 2 cores' worth of other work, and the
> cpu cells of both binaries read 4% to 8% above the 2026-12-22 table. BN254 is one quiet run
> of 10 verified proofs a cell, under half a core of other work. rapidsnark has no BLS12-381.

**trusted setup** (faster of cpu/metal in bold):

phase 1, powers of tau, run once for every circuit that follows:

| command            | input    | g16 cpu (s) | g16 metal (s) | snarkjs (s) |
| ------------------ | -------- | ----------: | ------------: | ----------: |
| `ptau new`         | power 14 |**0.01** |         — |     0.5 |
| `ptau contribute`  | power 19 |     8.7 |  **3.1**  |   162.3 |
| `ptau beacon`      | power 19 |     6.7 |  **3.2**  |   162.0 |
| `ptau prepare`     | power 20 |   206.7 | **55.2**  |  ~9,300 |
| `ptau verify`      | power 20 |  **7.4** |         — |   140.0 |
| `ptau verify` PPoT | power 20 | **60.9** |         — |  > 2,700 |
| `ptau truncate`    | power 20 | **0.22** |         — |     4.2 |

phase 2, the proving key, run once per circuit (`anon-aadhaar`, 1,115,080 constraints):

| command                     | domain | g16 cpu (s) | g16 metal (s) | snarkjs (s) |
| --------------------------- | ------ | ----------: | ------------: | ----------: |
| `setup` circom              | 2^21   |  **2.1** |       2.2 |   176.3 |
| `zkey contribute`           | 2^21   |      8.6 |   **2.4** |   144.2 |
| `zkey beacon`               | 2^21   |      7.1 |   **2.8** |   138.9 |
| `zkey verify` r1cs, exact   | 2^21   |  **3.2** |   **3.2** |   205.6 |
| `zkey verify` r1cs, random  | 2^21   |      4.2 |   **3.6** |         |

> inputs: `bench/ptau/local_19.ptau` for contribute and beacon, `ppot_0080_20.ptau` for
> prepare, truncate and the PPoT verify, `ppot_0080_21.ptau` for phase 2. The plain
> `ptau verify` row is a power-20 file made here (new, one contribution, a beacon,
> prepare); the PPoT file carries its full contribution chain, which is why it is 8x
> slower. snarkjs has one `zkey verify` and no `--check`; it was stopped unfinished after
> 45 minutes on the PPoT file. The `ptau new` to `ptau prepare` snarkjs cells are from
> 2026-09 (snarkjs did not change); the rest are one run of snarkjs 0.7.6 on 2026-11-18.
> Every snarkrs cell but `new` and `prepare` is from 2026-12-24 at `1ddce2f9`: the mean of
> two rounds interleaved with the `7e1ec06b` binary for `contribute`, `beacon` and phase 2,
> the median of three runs for the plain `verify` and `truncate`, one run for the PPoT verify.
> Phase 2 and the verifies started with at most 1.5 cores' worth of other work, the phase-1
> cpu rows with 1.2 to 2.7. The `7e1ec06b` binary on a quiet box was within 6% on every row
> but the PPoT verify, 73.2 s against 60.9 (64.8 in an earlier, busier run of `1ddce2f9`), so
> that one is about 15% faster now. `ptau new` keeps its 2026-12-22 cell, too short for this
> round's process timer, and `ptau prepare` keeps its 2026-12-22 cells: the only `1ddce2f9`
> run (224.9 cpu, 57.4 metal) had a busy core beside it, while `7e1ec06b` on a quiet box gave
> 207.6 and 53.7. The cpu and metal outputs of every deterministic command were byte-identical.

### g4dn.2xlarge

**warm**:

<table>
<thead>
<tr><th rowspan="2">program</th><th rowspan="2">curve</th><th rowspan="2" align="right">constraints</th><th>GPU</th><th colspan="3">CPU</th></tr>
<tr><th align="right">g16 cuda (ms)</th><th align="right">g16 cpu (ms)</th><th align="right">rapidsnark (ms)</th><th align="right">snarkjs, cold (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">13.1</td><td align="right">100.5</td><td align="right">139.2</td><td align="right">1773.2</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">18.5</td><td align="right">164.1</td><td align="right">225.1</td><td align="right">2486.0</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">11.5</td><td align="right">83.2</td><td align="right">129.1</td><td align="right">2322.7</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">56.5</td><td align="right">425.0</td><td align="right">914.9</td><td align="right">8147.6</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">36.1</td><td align="right">317.1</td><td align="right">507.6</td><td align="right">6802.5</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">30.1</td><td align="right">301.4</td><td align="right">476.0</td><td align="right">6648.0</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">212.0</td><td align="right">2349.4</td><td align="right">3870.5</td><td align="right">43219.2</td></tr>
</tbody>
</table>

> snarkjs has no warm mode (it re-reads the zkey on every proof), so its column is one fresh
> process per proof; the cold table below compares every prover that way. rapidsnark has no
> BLS12-381. TODO cells are BLS12-381 runs not measured yet.

**proving (cold)**, one fresh process per proof, key parse and GPU upload included:

<table>
<thead>
<tr><th rowspan="2">program</th><th rowspan="2">curve</th><th rowspan="2" align="right">constraints</th><th>GPU</th><th colspan="3">CPU</th></tr>
<tr><th align="right">g16 cuda (ms)</th><th align="right">g16 cpu (ms)</th><th align="right">rapidsnark (ms)</th><th align="right">snarkjs (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">398.5</td><td align="right">124.0</td><td align="right">142.8</td><td align="right">1773.2</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">408.5</td><td align="right">190.1</td><td align="right">226.2</td><td align="right">2486.0</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">416.4</td><td align="right">123.1</td><td align="right">131.9</td><td align="right">2322.7</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">TODO</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">503.5</td><td align="right">508.8</td><td align="right">919.8</td><td align="right">8147.6</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">504.9</td><td align="right">421.6</td><td align="right">515.8</td><td align="right">6802.5</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">499.6</td><td align="right">404.7</td><td align="right">484.7</td><td align="right">6648.0</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">TODO</td><td align="right">TODO</td><td align="right"></td><td align="right">TODO</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">1099.2</td><td align="right">2873.0</td><td align="right">3905.1</td><td align="right">43219.2</td></tr>
</tbody>
</table>

> note: g16 cpu here is built with `RUSTFLAGS="-C target-feature=+adx,+bmi2"`, as the x86_64 release binaries are. A build without the flags now runs the same field assembly, choosing the mulx multiply at run time when CPUID reports ADX and BMI2, and measured 1.5% to 3.0% slower on this box. Before that dispatch it was 1.5x to 1.6x slower and lost to rapidsnark on the two smallest circuits.

**proving (warm), BLS12-381 against BN254** on the same circuits, as on the M2 Max:

| program        | constraints | BLS12-381 cuda (ms) | BLS12-381 cpu (ms) | BN254 cuda (ms) | BN254 cpu (ms) |
| -------------- | ----------: | ------------------: | -----------------: | --------------: | -------------: |
| `js_2x2_d16`   |      10,153 |                32.6 |              101.3 |            10.9 |           60.8 |
| `js_8x8_d32`   |      70,357 |                80.4 |              430.6 |            41.4 |          249.6 |
| `js_16x16_d32` |     140,261 |               128.6 |              797.2 |            74.4 |          428.7 |

> both tables at `1d7cf605` on 2026-12-24, cross-built with `+adx,+bmi2`. The BLS12-381 table
> is medians of three interleaved rounds of 15 verified proofs. rapidsnark is its upstream
> `9f2d959` again, built on the box, so its column compares with the `7e1ec06b` record (within
> 1%). The `7e1ec06b` binary, interleaved on the same box, was within 2% of `1d7cf605` on every
> warm cell of both tables.

> note: constraint count is a poor predictor of proving time. e.g. `railgun-13x01` has fewer constraints than `keccak256` but takes more to prove.

to reproduce the benchmarks you can use the script on machine of interest:

```sh
bench/scripts/run-benchmark.sh --reps 10
```

`npm --prefix bench test` checks these warm proving tables against
`bench/results/machines/` and runs the table-check regressions, without running proofs.
The separate trusted setup tables are not covered. Suspect runs cannot support a table;
multiple records for one machine require an explicit source selection rather than silently
picking a newer run.

## using it from the command line

```sh
cargo install --path bin/snarkrs                     # CPU and WebGPU
cargo install --path bin/snarkrs --features metal    # + Apple Metal
cargo install --path bin/snarkrs --features cuda     # + NVIDIA CUDA
```

On x86_64 a plain install runs the field assembly, with the mulx multiply whenever the CPU
reports ADX and BMI2, so no `RUSTFLAGS` are needed. `RUSTFLAGS="-C target-feature=+adx,+bmi2"` buys the last few
percent, and the binary then refuses to start on a CPU without them.

The package and the binary are both `snarkrs`, a drop-in for the snarkjs 0.7.6 command line on Groth16 and
BN254: the same commands, aliases, positional file names and defaults, `-e=`/`-n=`/`-v`
options and exit codes (0 ok, 1 failed or invalid, 99 bad usage). Results such as `OK!`
print bare on stdout, and warnings and errors go to stderr as `warning:` and `error:`
lines. Every Groth16 command snarkjs has runs, including the inspection ones (`r1cs info`,
`r1cs print`, the `export json` commands, `wtns check`, `zkey export soliditycalldata`); a
PLONK or FFLONK command fails with exit 1 and says so. The help is not snarkjs' table:
`snarkrs --help` lists the commands and every shortcut (`g16p`, `zkc`, ...), `snarkrs
groth16 prove -h` gives one command's arguments and defaults, and a line naming no command
gets an error with a suggestion on stderr, still with exit 99.

```sh
snarkrs powersoftau new bn128 12                              # powersOfTau12_0000.ptau
snarkrs powersoftau contribute powersOfTau12_0000.ptau pot_0001.ptau -e=... -n=me
snarkrs powersoftau prepare phase2 pot_0001.ptau powersoftau.ptau
snarkrs powersoftau truncate powersoftau.ptau [--power 8,10]  # powersoftau_01.ptau ... _11.ptau
snarkrs groth16 setup circuit.r1cs powersoftau.ptau circuit_0000.zkey [--strict]
snarkrs zkey contribute circuit_0000.zkey circuit_final.zkey -e=...
snarkrs zkey verify circuit.r1cs powersoftau.ptau circuit_final.zkey [--check exact|random] [--strict]
snarkrs zkey export verificationkey circuit_final.zkey verification_key.json [--strict]
snarkrs groth16 prove circuit_final.zkey witness.wtns proof.json public.json \
        [--backend auto|cpu|wgpu|metal|cuda] [--stage-timings] [--self-verify true|false] \
        [--vkey verification_key.json] [--constant-work]
snarkrs groth16 verify verification_key.json public.json proof.json [--strict]
snarkrs wtns check circuit.r1cs witness.wtns                  # exit 1 names the failing constraint

snarkrs bench --artifacts <DIR> [--variant NAME]... [--reps N] \
        [--backend auto|cpu|wgpu|metal|cuda] [--mode cold-inprocess|cold-process|warm|both] \
        [--csv FILE]
```

The default backend is `cpu`. `--backend auto` picks the CPU or CUDA per proof: a CUDA proof
has a floor (about 12 ms warm, about 0.5 s for one proof per process, which is what the CLI
is) that a small circuit never repays. It counts the CPU's work (the domain size plus the
witness entries that are not 0 or 1, or every wire under `--constant-work`) per rayon
thread, and proves on CUDA above about 40,000 a thread for a CLI proof (32,000 under
`--constant-work`) and above 192 a thread warm. On a g4dn.2xlarge that sends `sha256`,
`rsa2048` and `keccak256` to the CPU and `railgun-13x01` and `anon-aadhaar` to the T4. The
thresholds are measured on a T4 (`bench/results/cuda-auto-2026-11-11.md`); `auto` never
picks Metal or wgpu, is the CPU in a build without `cuda`, and goes to the CPU with a
warning when the CUDA device does not open. A backend named on the command line is always
the one that runs.

The short aliases work too (`ptn`, `ptc`, `pt2`, `g16s`, `zkc`, `zkev`, `g16p`, `g16v`, ...),
and the ceremony commands generally take `--backend cpu|metal`, or `auto`, which is Metal
on BLS12-381 where it opens and the CPU on BN254. CUDA supports the
`ptau prepare` group FFT and the MSM behind `groth16 setup` and `zkey verify r1cs`, and key
scaling on BLS12-381 alone; WGPU supports none of those three ceremony seams. The output is what snarkjs expects, so the two are interchangeable
in either direction:

```sh
snarkrs g16p circuit.zkey circuit.wtns proof.json public.json --backend metal
snarkjs groth16 verify verification_key.json public.json proof.json    # OK!
```

`zkey verify` checks the A, B1 and B2 sections byte for byte, as snarkjs does, which in the
r1cs form means composing every point again. `--check random` (or `--check-random`) holds one
random linear combination of each section against the same combination of the Lagrange bases
instead, after checking every point is canonically encoded, on its curve and, for B2, in the
order-r subgroup. A wrong key passes it with probability under 2^-126. On a 2^25 circuit with
18.5 million signals the r1cs form takes 115 s instead of 210, at a 4.7 GB peak footprint
instead of 5.1. On a circuit whose coefficients are mostly +-1 composing is cheap and the
random check is the slower one, so the default stays exact; an exact run whose composing
took over twice its H check prints a `tip:` naming `--check random` (`SNARKRS_NO_TIPS=1`
hides it).

`--strict` refuses what snarkjs takes and the default takes with a warning on stderr:
`groth16 verify` a field string with leading zeros in public.json or proof.json, `groth16
setup` a circuit with circom's custom gates, which its key leaves unconstrained, and `zkey
export verificationkey` and `solidityverifier` a key whose phase 2 records no contribution
or beacons alone, whose delta nobody can be shown to have kept secret.

### BLS12-381

The curve is the files', read from their headers as snarkjs reads it: the zkey's for `groth16
prove` and `fullprove`, the vkey's `curve` for `groth16 verify`, the wasm's prime for `wtns
calculate` (circom `-p bls12381`). On a BLS12-381 file these run and match snarkjs: `groth16
prove`, `fullprove` and `verify`, `wtns calculate`, `debug` and `export json`, `zkey export
verificationkey` and `json`, `file info` and `trace`. snarkjs verifies the
proofs and snarkrs verifies snarkjs'. `bench` takes each variant's curve from its zkey, so
`--artifacts bench/artifacts-bls12381` times BLS12-381 on any of its backends. The whole
ceremony runs too, `powersoftau new bls12381` through `groth16 setup`, `zkey contribute`, `beacon`, `verify` and the bellman exchange, and
the r1cs commands with `wtns check`: every step that is deterministic writes snarkjs' bytes,
and each side verifies the other's contributions.

```sh
snarkrs wtns calculate circuit_js/circuit.wasm input.json witness.wtns   # -p bls12381
snarkrs groth16 prove circuit_final.zkey witness.wtns proof.json public.json
snarkjs groth16 verify verification_key.json public.json proof.json    # OK!
```

Every backend proves BLS12-381 on its own field, MSM and NTT code, apart from BN254's. Warm
js_16x16_d32 (2^18 domain):

| backend | BLS12-381 | BN254 |
| --- | --- | --- |
| cpu, M2 Max | 255 ms | 134 ms |
| metal, M2 Max | 75 ms | 37 ms |
| wgpu, M2 Max native | 163 ms | 149 ms |
| wgpu, Chrome on M2 Max | 257 ms | 248 ms |
| wgpu, Safari 27.2 on M2 Max | 829-909 ms | |
| wgpu, Safari on iPhone 17 Pro (iOS 26.3) | 9.7 s | |
| cuda, T4 (g4dn.2xlarge) | 129 ms | 74 ms |

`--backend auto` picks Metal from a 2^15 domain where it is built, then CUDA once the CPU's
share passes about 3,500 points a thread (between js_1x1_d8 and js_2x2_d16 on a T4's four
vCPUs; one proof per process there, js_16x16_d32 takes 0.78 s on CUDA against 1.8 s on the
CPU, and js_2x2_d16 0.37 s on CUDA against the CPU's 0.24), the CPU otherwise. The
browser prover is a second package, `crates/web --features bls12-381`, which the worker
loads when a BLS12-381 key arrives. Its traces equal native's in Chrome, Safari, on an
iPhone 17 Pro (iOS 26.3, tiny_mul to js_16x16_d32) and on an iPhone 16 Pro (iOS 26.0,
tiny_mul to js_8x8_d32, 7.7 s). iOS loses the device to long submissions sooner than macOS,
so MSMs are cut at 1 M additions a submission there against 4 M elsewhere. The Safari and
iPhone rows are from before wgpu ran the witness MSMs grouped by value and cut a piece's
submissions in time (Chrome was 816 ms then, native 309), and have not been run again.
The cpu, metal and native wgpu rows are `snarkrs bench` warm on 2026-12-24, the M2 Max's at
`1ddce2f9` (the BLS12-381 against BN254 table's runs; native wgpu is medians of the same six
interleaved rounds of 15 proofs, within 2.6% of `7e1ec06b`'s), the T4's at `1d7cf605`;
Chrome's BLS12-381 cell is the speed test page's warm median on 2026-12-22, and its BN254
cell is from 2026-12-09, as js_16x16_d32 is not on the page's BN254 ladder.

`bench/scripts/gen-real-bls12381.sh` builds BLS12-381 twins of the real circuits, sha256,
keccak256, rsa2048, tornado and anon-aadhaar, from the same circom sources with the BN254
builds' constraint counts (anon-aadhaar's from the vendored sources), on local single-party
ptaus. Tornado's MiMC and Pedersen and anon-aadhaar's Poseidon keep circomlib's BN254
constants, so those two are benchmark instances, not secure hashes. Railgun has no twin: its
EdDSA is on BabyJubJub, which is not a group over the BLS12-381 scalar field.

gnark keys on BLS12-381 prove on Metal, CUDA and wgpu too, from gnark's A.w and B.w rows
(js_16x16_d32 converted: wgpu 0.57 s against 2.5 s on the CPU, M2 Max under load 79-94).
The ceremony runs on Metal with `--backend metal` (or `auto`, which on BLS12-381 is Metal
where it is built and opens) and writes the CPU's bytes, so snarkjs' too. M2 Max on
2026-12-24 at `1ddce2f9`, one round with under 1.5 cores' worth of other work on the
machine (every row but one under 0.9), right after one round of the `7e1ec06b` binary on the
same quiet box, which was within 6% on every row (three earlier `1ddce2f9` rounds beside a
busy core ran up to 30% slower and are not used); the cpu and metal outputs were
byte-identical:

| command | input | cpu (s) | metal (s) |
| --- | --- | ---: | ---: |
| `ptau beacon` | power 17 | 3.6 | 1.6 |
| `ptau beacon` | power 19 | 13.9 | 6.2 |
| `ptau prepare phase2` | power 15 | 9.4 | 3.5 |
| `ptau prepare phase2` | power 17 | 40.8 | 14.3 |
| `groth16 setup` js_16x16_d32 | power 18 ptau | 3.9 | 2.8 |
| `zkey beacon` js_16x16_d32 | 2^18 | 1.7 | 0.70 |
| `zkey verify` exact js_16x16_d32 | 2^18 | 4.2 | 3.2 |
| `zkey verify` random js_16x16_d32 | 2^18 | 3.1 | 2.5 |

A prepare on Metal shares its blocks between the two sides: the device takes G1, where a
butterfly of the transform is 1.66 us against the pool's 3.88, and the pool takes G2, where
the device's 6.10 us is behind its 5.54.

A contribution's key is secret, so `contribute` takes constant-time ladders on the CPU and
on Metal alike (a kernel of its own, `bls_sec_mul_*`: every digit odd and nonzero, the table
read by a masked scan, complete formulas); a beacon's key is public and keeps the faster
kernel. M2 Max, the same runs:

| command | input | cpu (s) | metal (s) |
| --- | --- | ---: | ---: |
| `ptau contribute` | power 17 | 4.3 | 1.7 |
| `ptau contribute` | power 19 | 16.5 | 6.3 |
| `zkey contribute` js_16x16_d32 | 2^18 | 2.1 | 0.82 |

The ceremony runs on CUDA too (`--backend cuda`; `auto` takes it for the group FFT where
Metal is not built), again writing the CPU's bytes: the group FFT, the multiexp and setup's
slot sums, and the key scaling of every contribute and beacon command (a point and its
scalar a thread: the group FFT's ladder for a beacon, the constant-time `bls_sec_mul_*` for
a contribution's secret key; `auto` takes it for key scaling too).
g4dn.xlarge (T4, four vCPUs), three interleaved rounds:

| command | input | cpu (s) | cuda (s) |
| --- | --- | ---: | ---: |
| `ptau prepare phase2` | power 16 | 130 | 24.7 |
| `ptau convert` | power 16 | 27.0 | 3.5 |
| `ptau beacon` | power 12 | 0.80-0.81 | 0.51-0.52 |
| `ptau beacon` | power 16 | 11.8-11.9 | 2.8 |
| `ptau beacon` | power 20 (one round) | 185.3 | 39.1 |
| `ptau contribute` | power 12 | 0.95 | 0.46-0.47 |
| `ptau contribute` | power 16 | 13.6-13.7 | 1.8 |
| `zkey contribute` js_16x16_d32 | 2^18 | 13.5-13.6 | 1.8 |
| `ptau prepare phase2` | power 20 | about 2,600 (2^16's time scaled by n log n, not run) | 443 (one round) |
| `groth16 setup` js_2x2_d16 | power 16 ptau | 2.2-2.3 | 1.4 |
| `zkey verify r1cs` js_2x2_d16 | power 16 ptau | 2.4 | 1.5 |

> at `1d7cf605` on 2026-12-24; `convert` and `zkey verify` are one run each, as before. The
> `7e1ec06b` binary, one round on the same box, was within 2% on every power-16 row, so the
> moves from the 2026-12-08 record (the CPU's prepare and setup about 2x faster, CUDA's prepare,
> convert and power-20 prepare 6% to 7% slower) came before 0.3.0. Every output the two backends
> both wrote was byte-identical.

What it does not do yet:

- `--constant-work` runs on the CPU, Metal, `wgpu` and `cuda` (js_16x16_d32 across six
  witness shapes: on `wgpu` 0.52-0.63 s against 0.23-0.64 s variable, on a T4 0.36-0.37 s
  against 0.06-0.23 s); `--backend auto` keeps it on the CPU, and `--backend auto` never
  picks `wgpu`.
- The ceremony runs on the CPU, Metal and CUDA; `wgpu` is an error.

`zkey export solidityverifier` on a BLS12-381 key writes snarkrs' own contract, on the
[EIP-2537](https://eips.ethereum.org/EIPS/eip-2537) precompiles live on Ethereum since
Pectra (May 2025); snarkjs writes its BN254 contract for such a key, which verifies nothing.
Each `Fp` coordinate is two words, `(hi, lo)`, so `verifyProof` takes `uint256[4] _pA,
uint256[8] _pB, uint256[4] _pC` and the public signals, and `zkey export soliditycalldata`
on a BLS12-381 proof prints those words where snarkjs prints BN254-shaped ones no contract
takes. A verify transaction costs 229k gas at 3 public signals and 474k at 34, against 227k
and 446k for the BN254 contract on the same circuits (anvil, Prague).

A BLS12-381 key's G1 query is checked on the curve as it loads, not in the subgroup: the
batched subgroup test takes 0.38 s on js_16x16_d32 against 51 ms for the curve check. A bad point still cannot get a proof out, because `prove` verifies the proof before
writing it, and refuses an `A` or `C` outside the subgroup. `--subgroup-check` checks every
query point, G1 and G2, at load instead, on either curve: on js_16x16_d32 that adds about
0.3 to 0.6 s to a BLS12-381 proof and 3 s to a BN254 one.

### witnesses

`wtns calculate` and `groth16 fullprove` take circom's `circuit_js/circuit.wasm` or, with
`--native`, the native binary `circom --c` builds. The file's first bytes decide which, not
its name, and an executable is refused without `--native`, since it runs outside the sandbox:

```sh
snarkrs wtns calculate circuit_js/circuit.wasm input.json witness.wtns
snarkrs wtns calculate circuit_cpp/circuit input.json witness.wtns --native  # circuit.dat beside it
snarkrs wtns calculate circuit_js/circuit.wasm input.json witness.wtns --witness-timeout 60
snarkrs groth16 fullprove input.json circuit_js/circuit.wasm circuit_final.zkey \
        proof.json public.json [--backend cpu|wgpu|metal|cuda] [...groth16 prove's options]
```

The wasm runs in wasmtime, reads `input.json` the way snarkjs does, prints the circuit's
`log()` lines and its errors the way snarkjs does, and writes the same `.wtns` byte for
byte. `fullprove` keeps that witness in memory. A native binary runs as a subprocess and
`fullprove` hands it a private temp file that is zeroed and deleted once read. `wtns debug`
is wasm only. `--witness-timeout SECS` on `wtns calculate`, `wtns debug` and `fullprove`
stops the wasm with an error once it has run that long; a module compiled for it checks the
clock in every loop and call, 15 to 20% slower, so there is no limit by default, and a
native binary is refused with it. `--no-default-features --features wgpu` builds
without the `witness-wasm` feature: no wasmtime, native binaries only.

On a BLS12-381 key the binary is `circom --c -p bls12381`'s; the prime in the `.wtns` it
writes is what tells the curves apart, and a binary for the other curve is refused by name.

On Apple Silicon the C++ from `circom --c` does not build as it comes: `fr.cpp` passes
`uint64_t*` where GMP takes `mp_limb_t*`, which is `unsigned long` there, and `main.cpp`
includes `nlohmann/json.hpp`, which the generated Makefile never points at. `--no_asm`
leaves out `fr.asm` and the nasm it needs. With `brew install gmp nlohmann-json`, this
builds on either curve:

```sh
circom circuit.circom --c --no_asm [-p bls12381]
cd circuit_cpp
sed -i '' 's/uint64_t/mp_limb_t/g' fr.cpp fr.hpp
make CC="c++ -I$(brew --prefix)/include -L$(brew --prefix)/lib"   # links -lgmp
```

`--stage-timings` prints where the time went, which is the fastest way to find out whether
a circuit is MSM-bound or transform-bound (`keccak256`, one `groth16 prove` on the CPU):

```
backend        cpu
domain size    262144
gather      us       1651
ntt         us      36445
pointwise   us        829
msm         us      83335
assemble    us        472
verify      us       2874
attributed  us     125606
total       us     127098
proved in 127.1 ms
```

## using it as a library

```toml
snarkrs-lib = { version = "0.3", features = ["metal"] }
```

Proving needs an optimised build. In a debug build `prove` returns `ProveError::Unoptimized`
rather than run tens of times slower, so optimise dependencies there too, which keeps your
own code quick to compile and debug:

```toml
[profile.dev.package."*"]
opt-level = 3
```

The prover, verifier, key formats and CPU backend are always in. The rest is opt in, so a
build compiles only the backend it runs on:

| feature | adds |
| --- | --- |
| `metal` | `snarkrs_lib::metal`, Apple GPUs |
| `cuda` | `snarkrs_lib::cuda`, NVIDIA GPUs |
| `wgpu` | `snarkrs_lib::wgpu`, WebGPU |
| `ceremony` | `snarkrs_lib::ceremony`, powers of tau and phase 2 |
| `witness` | `snarkrs_lib::witness`, circom's native witness binary |
| `witness-wasm` | `witness` plus circom's `circuit.wasm` on wasmtime |
| `gnark` | `snarkrs_lib::gnark` and `gnark_solver`: gnark v0.14 keys, proofs and R1CS |
| `gnark-convert` | `gnark` plus `gnark_convert`: gnark keys and proofs to snarkjs and back |

```rust
use snarkrs_lib::{prove, verify, Backend, Bn254, ProvingKey, StageTimings, Witness};

// warm pk once for repeated proving the same circuit
let pk = ProvingKey::load("circuit.zkey".as_ref())?;
let n_public = pk.n_public;
let circuit = snarkrs_lib::metal::MetalBackend::new()?.prepare(pk)?;

let w = Witness::<Bn254>::load("circuit.wtns".as_ref())?;
let mut t = StageTimings::default();
let proof = prove(circuit.as_ref(), &w, &mut snarkrs_lib::rand::thread_rng(), &mut t)?;

let public = &w[1..=n_public];
verify(&circuit.key().vk, public, &proof)?;
snarkrs_lib::write_proof("proof.json".as_ref(), &proof)?;
snarkrs_lib::write_public("public.json".as_ref(), public)?;
```

Swap `MetalBackend` for `snarkrs_lib::CpuBackend` or `snarkrs_lib::cuda::CudaBackend` to change where
it runs; nothing else in the snippet changes, which is the point of the trait. A BLS12-381 key is
`ProvingKey<Bls12_381>`, proved on `CpuBackend<Bls12_381>` or on `snarkrs_lib::bls12_381`'s
`MetalBackend`, `CudaBackend` and `WgpuProver`.

`circuit.key()` preserves the dimensions, full verification key (including IC), and the
five assembly headers (`alpha_g1`, `beta_g1`, `beta_g2`, `delta_g1`, `delta_g2`). Bulk
coefficients and query vectors are backend-dependent and may be released after upload.
It is not guaranteed to be a complete key for preparing another backend; retain or reload
the original key for that.

The blinders come from the OS CSPRNG. There is no seed override on this path on purpose: a
reused `(r, s)` across two proofs of different witnesses leaks the witness, so the
deterministic entry point stays test-only.

### witness from memory

`prove` takes the witness as `&[Fr]`, so it never has to be a file:

```rust
use snarkrs_lib::witness::{Input, WitnessCalculator};
use snarkrs_lib::{prove, Backend, ProvingKey, StageTimings};

let pk = ProvingKey::load("circuit.zkey".as_ref())?;
let circuit = snarkrs_lib::metal::MetalBackend::new()?.prepare(pk)?;

// compile the wasm once, then one witness per input (feature `witness-wasm`)
let calc = WitnessCalculator::from_file("circuit_js/circuit.wasm".as_ref())?;
let w = calc.calculate(&Input::from_json_str(r#"{"a": "3", "b": "11"}"#)?)?;

let mut t = StageTimings::default();
let proof = prove(circuit.as_ref(), &w, &mut snarkrs_lib::rand::thread_rng(), &mut t)?;
```

`w` is just `1`, the public signals, then the other wires in circom's order (the second
column of the `.sym` file). Anything that computes it can feed `prove`, so the fastest
witness generator is one written in optimised Rust for your circuit, with no wasm and no
`.wtns` written and read back in between. `snarkrs` prints a tip saying so on stderr after
`wtns calculate` and `fullprove`; `SNARKRS_NO_TIPS=1` turns it off.

## what it checks

These APIs have checked defaults and explicit `_unchecked` alternatives for input you
already trust. This is not a claim that every entry point has an unchecked twin:

| checked | what it adds | unchecked |
| --- | --- | --- |
| `ProvingKey::load`, `from_bytes` | every point on the curve; refuses a key with no phase-2 contribution | `load_unchecked`, `from_bytes_unchecked` |
| `VerifyingKey::from_json` | refuses a key anyone can forge against | `from_json_unchecked` |
| `solidity_verifier`, `export_verification_key`, `zkey export solidityverifier` and `verificationkey` | refuse a key with no phase-2 contribution, which snarkjs exports | `_with(.., Blinding::AllowForBenchmarks)`, `--allow-unblinded` |
| `verify` | proof points on the curve, in the subgroup, not infinity | `verify_unchecked` |
| `prove` | verifies its own proof before returning it | `prove_unchecked` |

The check in `prove` is also what stops a hostile zkey from reading the witness out of the
proof, so a key from someone else should only ever meet `prove`, and should still be checked
with `snarkrs zkey verify` against the circuit and the ptau. Proving time depends on how many
witness entries are zero or one unless you pass `--constant-work` (cpu, metal, wgpu and cuda
backends on both curves, with circuit-dependent overhead). This fixes the
scalar-dependent MSM sizing and disables zero/one fast paths, not all witness-dependent work:
GPU bucket occupancy, atomics contention and accumulation still depend on the witness.
Constant-work is not constant-time. CUDA's bounded Tesla T4 validation and measured overhead are in the
[backend matrix](BACKENDS.md#evidence). The audit and its current status are in
[`security/README.md`](security/README.md).

What is left after the December 2026 audit:

- Under `--constant-work` the CPU still proves a witness of mostly zeros and ones slower
  than a dense one, because a zero digit's dummy addition costs more than a nonzero digit's
  batched fill: 21% on a 2^16-point BN254 G1 MSM, 34% on BLS12-381. On every backend which
  bucket an entry lands in follows the witness.
- A ceremony record's kind and a beacon's parameters are covered by no hash, in snarkjs'
  format as in ours. `powersoftau verify --strict` and `zkey verify --strict` refuse a chain
  of beacons alone, which catches a mistake but not a relabelled record. Only `powersoftau
  verify` reads a ptau's kinds: `groth16 setup` and `zkey verify` take a ptau of beacons
  alone with nothing said.
- `groth16 setup` ignores circom's custom-gate sections, as snarkjs does, and says so;
  `--strict` refuses such a circuit.
- GPU results are checked by sampling: a ceremony's device products are compared with the
  CPU at a few points, Metal and CUDA MSM partials are held to the curve and group FFT
  blocks to their sum, and a proof is caught by `prove`'s self-verify. For a ceremony file
  the backstop is the next party's `powersoftau verify` or `zkey verify`.

## References

- [Remco Bloemen: The Groth16 prover, step by step](https://xn--2-umb.com/22/groth16/).
- [iden3/snarkjs](https://github.com/iden3/snarkjs)
- [iden3/rapidsnark](https://github.com/iden3/rapidsnark)
- [arkworks-rs/circom-compat](https://github.com/arkworks-rs/circom-compat)
- [0xPARC/zk-bug-tracker](https://github.com/0xPARC/zk-bug-tracker)
- [Groth16 proof malleability](https://ethresear.ch/t/transaction-malleability-attack-of-groth16-proof/15881).
- [Perpetual Powers of Tau](https://github.com/privacy-ethereum/perpetualpowersoftau).
