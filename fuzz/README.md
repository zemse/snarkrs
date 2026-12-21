# Format fuzzing

cargo-fuzz targets for every reader that takes a file from someone else. Each target hands
its input to the public reader on BN254 and on BLS12-381 and walks whatever it accepts; an
error is the right answer to garbage, and a panic, an abort, a timeout or an allocation past
`-rss_limit_mb` is a bug. Its own workspace, excluded from the root, so a normal build never
compiles libFuzzer.

| Target | Reader |
|---|---|
| `ptau` | `PtauOf::from_bytes`, then the header, `info`, the contribution chain and the first points of every section |
| `ptau_verify` | `phase1::verify_with_of`, beacons above 2^12 refused |
| `zkey` | `ProvingKeyOf::from_bytes` and `from_bytes_unchecked` |
| `r1cs` | `R1csOf::from_bytes`, the constraints, nonzeros, labels and every coefficient |
| `wtns` | `WitnessOf::from_bytes` |
| `gnark_vk` | `GnarkVerifyingKeyOf::from_bytes_with`, compatible and strict |
| `gnark_proof` | `read_proof_of` and `read_public_of` |
| `gnark_witness` | `GnarkWitnessOf::from_bytes` |
| `gnark_pk` | `GnarkProvingKeyOf::from_bytes` |
| `json_proof`, `json_public` | `proof_from_str_with`, `public_from_str_with`, compatible and strict |
| `json_vkey` | `VerifyingKeyOf::from_json_str_unchecked`, then `check_structure` |
| `input_json` | `Input::from_json_str`, then tiny_mul's calculator on each curve |
| `bellman` | `import_bellman_of` onto tiny_mul's key, and `bellman_contribute_with_of` |

`seeds/<target>` holds the starting corpus: tiny_mul's files on both curves, gnark's toy
files, and power-2 ptaus from snarkjs 0.7.6 (fresh, one contribution, a beacon, prepared).
`gnark_pk` also reads `test-support/gnark`. `regressions/<target>` holds minimized inputs
that once crashed, and `cargo test --release` runs every seed and regression through its
target's body without libFuzzer.

```sh
cargo +nightly fuzz run zkey corpus/zkey seeds/zkey -- -max_total_time=300 -rss_limit_mb=4096
./run-all.sh 300     # every target in turn, one job each
cargo test --release
```

`corpus/`, `artifacts/` and `logs/` are not tracked.
