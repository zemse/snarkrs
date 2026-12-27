# snarkrs

- Snarkjs compatible .zkey and .wtns format
- CPU (pure rust)
- Apple Metal
- NVIDIA CUDA
- WebGPU ([benchmark in your browser now](https://gpu-snark.vercel.app/))
- BN254 and BLS12-381 support
- Backends behind a rust feature flags
- Library support

| package | for | install |
| --- | --- | --- |
| [`@snarkrs/web`](npm/web) | the browser, on WebGPU | `npm install @snarkrs/web` |
| [`@snarkrs/native`](npm/snarkrs) | Node: snarkjs' Groth16 API, warm proving and the CLI, on Metal, CUDA or the CPU | `npm install @snarkrs/native` |
| `snarkrs` on crates.io | the CLI as a binary | `cargo binstall snarkrs` |
| `snarkrs-lib` | Rust | `snarkrs-lib = "0.3"` |

## benchmarks

### apple-m2-max

**proving**:

<table>
<thead>
<tr><th rowspan="2">program</th><th rowspan="2">curve</th><th rowspan="2" align="right">constraints</th><th>GPU</th><th colspan="3">CPU</th></tr>
<tr><th align="right">snarkrs metal (ms)</th><th align="right">snarkrs cpu (ms)</th><th align="right">rapidsnark v0.1.0 (ms)</th><th align="right">snarkjs 0.8.1, cold (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">20,135</td><td align="right">36.6</td><td align="right">64.0</td><td align="right">111.5</td><td align="right">881.6</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">12.4</td><td align="right">33.6</td><td align="right">63.0</td><td align="right">631.2</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">50.7</td><td align="right">110.7</td><td align="right">211.4</td><td align="right">1433.4</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">15.8</td><td align="right">54.4</td><td align="right">99.1</td><td align="right">879.1</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">24.3</td><td align="right">54.8</td><td align="right">95.3</td><td align="right">872.7</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">9.9</td><td align="right">30.2</td><td align="right">56.8</td><td align="right">677.7</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">141,276</td><td align="right">82.5</td><td align="right">251.3</td><td align="right">677.5</td><td align="right">3938.3</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">35.0</td><td align="right">139.2</td><td align="right">367.4</td><td align="right">2594.7</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">103.2</td><td align="right">192.6</td><td align="right">353.6</td><td align="right">2686.0</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">28.3</td><td align="right">102.2</td><td align="right">201.9</td><td align="right">1991.4</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">54.8</td><td align="right">184.2</td><td align="right">322.7</td><td align="right">2211.4</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">25.5</td><td align="right">98.2</td><td align="right">190.3</td><td align="right">1664.3</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">321.5</td><td align="right">1433.9</td><td align="right">2374.9</td><td align="right">16327.0</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">155.8</td><td align="right">728.9</td><td align="right">1521.7</td><td align="right">12300.7</td></tr>
</tbody>
</table>

**trusted setup phase 1** (BN254):

| command            | input    | snarkrs cpu (s) | snarkrs metal (s) | snarkjs (s) |
| ------------------ | -------- | ----------: | ------------: | ----------: |
| `ptau new`         | power 14 |**0.01** |         — |     0.5 |
| `ptau contribute`  | power 19 |     8.7 |  **3.1**  |   162.3 |
| `ptau beacon`      | power 19 |     6.7 |  **3.2**  |   162.0 |
| `ptau prepare`     | power 20 |   206.7 | **55.2**  |  ~9,300 |
| `ptau verify`      | power 20 |  **7.4** |         — |   140.0 |
| `ptau verify` PPoT | power 20 | **60.9** |         — |  > 2,700 |
| `ptau truncate`    | power 20 | **0.22** |         — |     4.2 |

**trusted setup phase 2** (BN254):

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
<tr><th align="right">snarkrs cuda (ms)</th><th align="right">snarkrs cpu (ms)</th><th align="right">rapidsnark v0.1.0 (ms)</th><th align="right">snarkjs 0.8.1, cold (ms)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2"><code>railgun-01x01</code></td><td>BLS12-381</td><td align="right">20,135</td><td align="right">50.7</td><td align="right">182.2</td><td align="right">209.9</td><td align="right">3126.2</td></tr>
<tr><td>BN254</td><td align="right">20,135</td><td align="right">13.3</td><td align="right">101.4</td><td align="right">134.9</td><td align="right">1798.0</td></tr>
<tr><td rowspan="2"><code>tornado</code></td><td>BLS12-381</td><td align="right">28,275</td><td align="right">58.6</td><td align="right">330.5</td><td align="right">397.4</td><td align="right">5616.9</td></tr>
<tr><td>BN254</td><td align="right">28,275</td><td align="right">18.6</td><td align="right">164.9</td><td align="right">218.9</td><td align="right">2719.2</td></tr>
<tr><td rowspan="2"><code>sha256</code></td><td>BLS12-381</td><td align="right">59,281</td><td align="right">24.2</td><td align="right">156.8</td><td align="right">179.4</td><td align="right">2905.5</td></tr>
<tr><td>BN254</td><td align="right">59,281</td><td align="right">11.6</td><td align="right">83.1</td><td align="right">125.6</td><td align="right">2044.3</td></tr>
<tr><td rowspan="2"><code>railgun-13x01</code></td><td>BLS12-381</td><td align="right">141,276</td><td align="right">159.5</td><td align="right">817.5</td><td align="right">1378.8</td><td align="right">15462.7</td></tr>
<tr><td>BN254</td><td align="right">141,276</td><td align="right">57.7</td><td align="right">427.8</td><td align="right">894.4</td><td align="right">8297.6</td></tr>
<tr><td rowspan="2"><code>rsa2048</code></td><td>BLS12-381</td><td align="right">190,945</td><td align="right">88.8</td><td align="right">668.1</td><td align="right">732.1</td><td align="right">9851.7</td></tr>
<tr><td>BN254</td><td align="right">190,945</td><td align="right">36.0</td><td align="right">317.4</td><td align="right">512.0</td><td align="right">6207.5</td></tr>
<tr><td rowspan="2"><code>keccak256</code></td><td>BLS12-381</td><td align="right">239,176</td><td align="right">65.6</td><td align="right">639.1</td><td align="right">673.4</td><td align="right">8010.9</td></tr>
<tr><td>BN254</td><td align="right">239,176</td><td align="right">30.4</td><td align="right">302.6</td><td align="right">483.5</td><td align="right">5214.4</td></tr>
<tr><td rowspan="2"><code>anon-aadhaar</code></td><td>BLS12-381</td><td align="right">1,152,888</td><td align="right">510.1</td><td align="right">4322.4</td><td align="right">5489.2</td><td align="right">59922.6</td></tr>
<tr><td>BN254</td><td align="right">1,115,080</td><td align="right">215.5</td><td align="right">2361.5</td><td align="right">3910.4</td><td align="right">39074.9</td></tr>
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
snarkrs powersoftau contribute pot_0000.ptau pot_0001.ptau -n=me        # asks for a random text
snarkrs powersoftau beacon pot_0001.ptau pot_beacon.ptau <hex> 10
snarkrs powersoftau prepare phase2 pot_beacon.ptau pot_final.ptau
snarkrs powersoftau verify pot_final.ptau
```

### phase 2: the circuit's proving key

```sh
snarkrs groth16 setup circuit.r1cs pot_final.ptau circuit_0000.zkey
snarkrs zkey contribute circuit_0000.zkey circuit_0001.zkey -n=me
snarkrs zkey beacon circuit_0001.zkey circuit_final.zkey <hex> 10
snarkrs zkey verify circuit.r1cs pot_final.ptau circuit_final.zkey
snarkrs zkey export verificationkey circuit_final.zkey verification_key.json
```

A contribution prints the hash it builds on before it asks for anything; `--expect HASH` refuses
a file at any other. Its key is in memory locked in RAM and zeroed after use, or it does not start:
raise `ulimit -l`, turn swap off, or pass `--allow-swap`. A text given with `-e=TEXT` is in the
process list and the shell's history, so scripts alone should use it.

The ceremony commands take `--backend metal` on Apple GPUs.
They print their progress on stderr; `SNARKRS_NO_PROGRESS=1` turns it off.

### gnark

Keys, proofs and witnesses of gnark v0.14, on both curves:

```sh
snarkrs gnark solve circuit.r1cs witness.bin solution.bin
snarkrs gnark prove pk.dump vk.bin solution.bin proof.bin public.bin
snarkrs gnark verify vk.bin public.bin proof.bin
snarkrs gnark export zkey pk.dump vk.bin circuit.r1cs circuit.zkey   # to snarkjs' files
snarkrs gnark import zkey circuit.zkey pk.dump vk.bin                # from them
```

`export` and `import` take `wtns`, `vkey`, `proof` and `public` too. `snarkrs gnark --help` has
the Go that writes each file. Metal and WebGPU prove a gnark key on BLS12-381 only, and circuits
with commitments (`api.Commit`) are not supported.

### which backend is faster here

```sh
snarkrs speed                      # both curves
snarkrs speed --curve bls12381     # one
```

`snarkrs speed` measures this machine's CPU against every GPU backend that opens: field and
curve operations a second, the kernels behind each command, then a suggested `--backend` for
phase 1, phase 2 and proving, with the size a GPU starts to win from. Run it on an idle machine;
`--seconds 1` is slower and surer.

It keeps what it measured in `~/.cache/snarkrs-speed/profile.json`, and `--backend auto` then
takes the backend that was faster on this machine at the command's own size. Without a profile,
or where it cannot tell, `auto` goes by fixed rules. `-v` says which backend it took and why. The
default stays `--backend cpu`. `snarkrs speed --no-save` keeps nothing;
`SNARKRS_SPEED_PROFILE=FILE` moves the file and `SNARKRS_SPEED_PROFILE=0` ignores it.

## using it as a library

Working examples, each loading the key once and proving warm, on the small circuit in
[`examples/fixtures/multiplier`](examples/fixtures/multiplier):

- [`examples/web`](examples/web): the browser, with `@snarkrs/web` on WebGPU
  ([package README](npm/web)).
- [`examples/rust`](examples/rust): Rust, with `snarkrs-lib` on the CPU, Metal or CUDA,
  computing each witness from memory instead of a `.wtns` file.
- [`examples/node`](examples/node): Node, with `@snarkrs/native` on the CPU, Metal or
  CUDA, a small ceremony through snarkjs' API, plus `npx snarkrs` for the CLI.

For Rust, add the crate and optimise dependencies in debug builds, since `prove` refuses to run
unoptimised:

```toml
[dependencies]
snarkrs-lib = { version = "0.3", features = ["metal"] }   # or "cuda", "wgpu"

[profile.dev.package."*"]
opt-level = 3
```

A proof from files, on whichever curve the zkey is and the backend `--backend auto` would take:

```rust
use snarkrs_lib::{formats::probe, on_curve, prove_files, BackendChoice, ProveOptions};

let zkey = std::path::Path::new("circuit.zkey");
let options = ProveOptions {
    backend: BackendChoice::Auto,
    ..ProveOptions::default()
};
on_curve!(probe::zkey_curve(zkey)?, C => {
    let proved = prove_files::<C>(zkey, "circuit.wtns".as_ref(), &options)?;
    snarkrs_lib::write_proof("proof.json".as_ref(), &proved.proof)?;
    snarkrs_lib::write_public("public.json".as_ref(), &proved.public)?;
});
```

`fullprove` takes a function that computes the witness instead of a `.wtns`. `auto::Auto` picks a
backend for a key you hold and prove with many times.

## security

Reviewed internally only, with the reports in [security/README.md](security/README.md). There has
been no external audit.

## References

- [Remco Bloemen: The Groth16 prover, step by step](https://xn--2-umb.com/22/groth16/).
- [iden3/snarkjs](https://github.com/iden3/snarkjs)
- [iden3/rapidsnark](https://github.com/iden3/rapidsnark), compared at [v0.1.0](https://github.com/iden3/rapidsnark/releases/tag/v0.1.0)
- [arkworks-rs/circom-compat](https://github.com/arkworks-rs/circom-compat)
- [0xPARC/zk-bug-tracker](https://github.com/0xPARC/zk-bug-tracker)
- [Groth16 proof malleability](https://ethresear.ch/t/transaction-malleability-attack-of-groth16-proof/15881).
- [Perpetual Powers of Tau](https://github.com/privacy-ethereum/perpetualpowersoftau).
