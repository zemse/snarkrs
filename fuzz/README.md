# Format fuzzing

cargo-fuzz targets for every reader that takes a file from someone else. Each target hands
its input to the public reader on BN254 and on BLS12-381 and walks whatever it accepts; an
error is the right answer to garbage, and a panic, an abort, a timeout or an allocation past
`-rss_limit_mb` is a bug. Its own workspace, excluded from the root, so a normal build never
compiles libFuzzer.

| Target | Reader |
|---|---|
| `ptau` | `PtauOf::from_bytes`, then the header, `info`, the contribution chain and the first points of every section |
| `ptau_verify` | `phase1::verify_options_of`, beacons above 2^12 refused |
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

First run, 2026-12-22, `82ee279b` on an M2 Max under other load, 300 s a target, one job,
`-rss_limit_mb=4096 -timeout=10`: no crash, panic, OOM or timeout on any target.

| Target | Execs | exec/s | Coverage | Features | Corpus |
|---|---|---|---|---|---|
| `bellman` | 14,171 | 47 | 10,177 | 23,105 | 1,170 |
| `gnark_pk` | 50,707 | 168 | 1,755 | 5,380 | 534 |
| `gnark_proof` | 828,286 | 2,751 | 1,868 | 4,007 | 739 |
| `gnark_vk` | 368,202 | 1,223 | 1,727 | 4,640 | 668 |
| `gnark_witness` | 904,331 | 3,004 | 875 | 2,035 | 283 |
| `input_json` | 988,787 | 3,285 | 5,769 | 10,502 | 1,226 |
| `json_proof` | 992,563 | 3,297 | 2,168 | 6,404 | 918 |
| `json_public` | 1,013,870 | 3,368 | 1,462 | 4,791 | 908 |
| `json_vkey` | 964,267 | 3,203 | 2,216 | 7,507 | 916 |
| `ptau` | 152,711 | 507 | 3,358 | 9,731 | 441 |
| `ptau_verify` | 25,887 | 86 | 10,964 | 37,487 | 1,138 |
| `r1cs` | 1,013,920 | 3,368 | 617 | 1,239 | 202 |
| `wtns` | 1,026,672 | 3,410 | 613 | 825 | 101 |
| `zkey` | 345,761 | 1,148 | 3,153 | 9,068 | 935 |

`bellman`, `ptau_verify` and `gnark_pk` are the thin ones: a scratch file and pairings per
input, or a 1.2 MB seed. They want hours, not minutes.
