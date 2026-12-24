# gpu snark: snarkrs

- Snarkjs compatible .zkey and .wtns format
- CPU (pure rust)
- Apple Metal
- NVIDIA CUDA
- WebGPU ([demo](https://gpu-snark.vercel.app/))
- BN254 and BLS12-381 support
- Backends behind a rust feature flags
- Library support

**[Live benchmark in your browser](https://gpu-snark.vercel.app/)**: proves real circuits on
your GPU with WebGPU, next to snarkjs on the same machine.

| package | for | install |
| --- | --- | --- |
| [`@snarkrs/web`](npm/web) | the browser, on WebGPU | `npm install @snarkrs/web` |
| `snarkrs` on npm | Node: the CLI and warm proving on Metal, CUDA or the CPU | `npm install snarkrs` |
| `snarkrs` on crates.io | the CLI as a binary | `cargo binstall snarkrs` |
| `snarkrs-lib` | Rust | `snarkrs-lib = "0.3"` |

## in the browser: @snarkrs/web

The same prover, compiled to wasm and running on the user's GPU through WebGPU. It takes
snarkjs' `.zkey` and `.wtns` and returns snarkjs' `proof.json` and `public.json`, for BN254
and BLS12-381 keys. Load the key once, then every proof reuses it:

```sh
npm install @snarkrs/web
```

```js
import { Prover } from "@snarkrs/web";

const prover = await Prover.load(zkeyBytes);                    // parsed and uploaded once
const { proof, publicSignals } = await prover.prove(wtnsBytes); // warm
const ok = await Prover.verify(vkeyJson, publicSignals, proof);
```

`ProverWorker` from `@snarkrs/web/worker` has the same API and runs off the main thread. A
warm sha256 proof takes 48 ms (BN254) and 67 ms (BLS12-381) in Chrome on an M2 Max. WebGPU is
required: Chrome and Edge 113+, Safari 26+. See the [package README](npm/web) for workers,
bundlers and options, and the [demo](https://gpu-snark.vercel.app/) to time it on your machine.

## benchmarks

### apple-m2-max

**proving**:

<table>
<thead>
<tr><th rowspan="2">program</th><th rowspan="2">curve</th><th rowspan="2" align="right">constraints</th><th>GPU</th><th colspan="3">CPU</th></tr>
<tr><th align="right">snarkrs metal (ms)</th><th align="right">snarkrs cpu (ms)</th><th align="right">rapidsnark (ms)</th><th align="right">snarkjs, cold (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">20,135</td><td align="right">37.0</td><td align="right">59.4</td><td align="right"></td><td align="right">1524.8</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">12.2</td><td align="right">30.2</td><td align="right">74.0</td><td align="right">881.1</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">44.5</td><td align="right">105.8</td><td align="right"></td><td align="right">2479.4</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">15.2</td><td align="right">46.7</td><td align="right">121.9</td><td align="right">1268.8</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">24.2</td><td align="right">48.8</td><td align="right"></td><td align="right">1738.8</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">9.7</td><td align="right">25.6</td><td align="right">72.4</td><td align="right">1148.4</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">141,276</td><td align="right">83.4</td><td align="right">241.9</td><td align="right"></td><td align="right">7716.9</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">34.2</td><td align="right">123.6</td><td align="right">422.7</td><td align="right">4362.3</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">101.8</td><td align="right">184.0</td><td align="right"></td><td align="right">6428.8</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">28.5</td><td align="right">93.3</td><td align="right">342.4</td><td align="right">3983.4</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">54.7</td><td align="right">184.5</td><td align="right"></td><td align="right">5442.5</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">25.6</td><td align="right">88.5</td><td align="right">287.3</td><td align="right">3404.8</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">322.4</td><td align="right">1362.9</td><td align="right"></td><td align="right">36635.5</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">153.8</td><td align="right">655.6</td><td align="right">2106.8</td><td align="right">22869.1</td></tr>
</tbody>
</table>

**trusted setup phase 1**:

| command            | input    | snarkrs cpu (s) | snarkrs metal (s) | snarkjs (s) |
| ------------------ | -------- | ----------: | ------------: | ----------: |
| `ptau new`         | power 14 |**0.01** |         — |     0.5 |
| `ptau contribute`  | power 19 |     8.7 |  **3.1**  |   162.3 |
| `ptau beacon`      | power 19 |     6.7 |  **3.2**  |   162.0 |
| `ptau prepare`     | power 20 |   206.7 | **55.2**  |  ~9,300 |
| `ptau verify`      | power 20 |  **7.4** |         — |   140.0 |
| `ptau verify` PPoT | power 20 | **60.9** |         — |  > 2,700 |
| `ptau truncate`    | power 20 | **0.22** |         — |     4.2 |

**trusted setup phase 2**:

| command                     | domain | snarkrs cpu (s) | snarkrs metal (s) | snarkjs (s) |
| --------------------------- | ------ | ----------: | ------------: | ----------: |
| `setup` circom              | 2^21   |  **2.1** |       2.2 |   176.3 |
| `zkey contribute`           | 2^21   |      8.6 |   **2.4** |   144.2 |
| `zkey beacon`               | 2^21   |      7.1 |   **2.8** |   138.9 |
| `zkey verify` r1cs, exact   | 2^21   |  **3.2** |   **3.2** |   205.6 |
| `zkey verify` r1cs, random  | 2^21   |      4.2 |   **3.6** |         |


### g4dn.2xlarge

**proving**:

<table>
<thead>
<tr><th rowspan="2">program</th><th rowspan="2">curve</th><th rowspan="2" align="right">constraints</th><th>GPU</th><th colspan="3">CPU</th></tr>
<tr><th align="right">snarkrs cuda (ms)</th><th align="right">snarkrs cpu (ms)</th><th align="right">rapidsnark (ms)</th><th align="right">snarkjs, cold (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">20,135</td><td align="right">51.2</td><td align="right">177.8</td><td align="right"></td><td align="right">2726.6</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">13.1</td><td align="right">100.5</td><td align="right">139.2</td><td align="right">1773.2</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">57.4</td><td align="right">335.3</td><td align="right"></td><td align="right">4353.1</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">18.5</td><td align="right">164.1</td><td align="right">225.1</td><td align="right">2486.0</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">24.1</td><td align="right">155.7</td><td align="right"></td><td align="right">3135.2</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">11.5</td><td align="right">83.2</td><td align="right">129.1</td><td align="right">2322.7</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">141,276</td><td align="right">161.8</td><td align="right">776.3</td><td align="right"></td><td align="right">12836.2</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">56.5</td><td align="right">425.0</td><td align="right">914.9</td><td align="right">8147.6</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">87.8</td><td align="right">655.4</td><td align="right"></td><td align="right">10034.6</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">36.1</td><td align="right">317.1</td><td align="right">507.6</td><td align="right">6802.5</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">64.9</td><td align="right">632.6</td><td align="right"></td><td align="right">9950.3</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">30.1</td><td align="right">301.4</td><td align="right">476.0</td><td align="right">6648.0</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">504.7</td><td align="right">4239.0</td><td align="right"></td><td align="right">58002.2</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">212.0</td><td align="right">2349.4</td><td align="right">3870.5</td><td align="right">43219.2</td></tr>
</tbody>
</table>

to reproduce the benchmarks you can use the script on machine of interest:

```sh
bench/scripts/run-benchmark.sh --reps 10 --curve both
```

## install

Prebuilt binary, with Metal on macOS and CUDA on Linux and Windows:

```sh
cargo binstall snarkrs
```

Or build from source:

```sh
git clone https://github.com/zemse/snarkrs && cd snarkrs
cargo install --path bin/snarkrs                     # CPU and WebGPU
cargo install --path bin/snarkrs --features metal    # + Apple Metal
cargo install --path bin/snarkrs --features cuda     # + NVIDIA CUDA
```

## using the cli

`snarkrs` takes the same commands, file names and flags as snarkjs, so you can swap one for
the other in a script. `snarkrs --help` lists every command and shortcut.

### proving

```sh
snarkrs wtns calculate circuit_js/circuit.wasm input.json witness.wtns
snarkrs groth16 prove circuit_final.zkey witness.wtns proof.json public.json --backend metal
snarkrs groth16 verify verification_key.json public.json proof.json
```

`--backend` is `cpu` (default), `metal`, `cuda`, `wgpu` or `auto`. The proof is the same
format snarkjs writes, so `snarkjs groth16 verify` accepts it too.

### phase 1: powers of tau (once, shared by every circuit)

```sh
snarkrs powersoftau new bn128 12 pot_0000.ptau                # or bls12381
snarkrs powersoftau contribute pot_0000.ptau pot_0001.ptau -n=me -e=random-text
snarkrs powersoftau beacon pot_0001.ptau pot_beacon.ptau <hex> 10
snarkrs powersoftau prepare phase2 pot_beacon.ptau pot_final.ptau
snarkrs powersoftau verify pot_final.ptau
```

### phase 2: the circuit's proving key

```sh
snarkrs groth16 setup circuit.r1cs pot_final.ptau circuit_0000.zkey
snarkrs zkey contribute circuit_0000.zkey circuit_0001.zkey -n=me -e=random-text
snarkrs zkey beacon circuit_0001.zkey circuit_final.zkey <hex> 10
snarkrs zkey verify circuit.r1cs pot_final.ptau circuit_final.zkey
snarkrs zkey export verificationkey circuit_final.zkey verification_key.json
```

The ceremony commands take `--backend metal` on Apple GPUs.

## using it as a library

```toml
[dependencies]
snarkrs-lib = { version = "0.3", features = ["metal"] }   # or "cuda", "wgpu"

# proving refuses to run unoptimised, so optimise dependencies in debug builds too
[profile.dev.package."*"]
opt-level = 3
```

```rust
use snarkrs_lib::{prove, verify, Backend, Bn254, ProvingKey, StageTimings, Witness};

// load and upload the key once, then prove as many times as you like
let pk = ProvingKey::load("circuit.zkey".as_ref())?;
let n_public = pk.n_public;
let circuit = snarkrs_lib::metal::MetalBackend::new()?.prepare(pk)?; // or snarkrs_lib::CpuBackend

let w = Witness::<Bn254>::load("circuit.wtns".as_ref())?;
let proof = prove(circuit.as_ref(), &w, &mut snarkrs_lib::rand::thread_rng(), &mut StageTimings::default())?;
verify(&circuit.key().vk, &w[1..=n_public], &proof)?;
```

Witness from memory: `prove` takes the witness as `&[Fr]`, so it never has to be a `.wtns`
file. A witness generator written in Rust for your circuit can hand it over directly (see
[`readme_library_usage.rs`](crates/lib/examples/readme_library_usage.rs)).

## References

- [Remco Bloemen: The Groth16 prover, step by step](https://xn--2-umb.com/22/groth16/).
- [iden3/snarkjs](https://github.com/iden3/snarkjs)
- [iden3/rapidsnark](https://github.com/iden3/rapidsnark)
- [arkworks-rs/circom-compat](https://github.com/arkworks-rs/circom-compat)
- [0xPARC/zk-bug-tracker](https://github.com/0xPARC/zk-bug-tracker)
- [Groth16 proof malleability](https://ethresear.ch/t/transaction-malleability-attack-of-groth16-proof/15881).
- [Perpetual Powers of Tau](https://github.com/privacy-ethereum/perpetualpowersoftau).
