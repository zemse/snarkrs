# `snarkrs speed` on CUDA, 2026-12-25

Its first run on CUDA, held against the commands themselves. One g4dn.2xlarge (Tesla T4, driver
595.112.13, 8 vCPU, Xeon 8259CL), main `0cf8c22a` cross-built with `+adx,+bmi2`, the box
otherwise idle. `speed` ran four times: first use, again, `--seconds 1` and `--json`. The real
runs are wall clock around one process, median ms of 3 (contribute, setup, zkey contribute), 5
(prove, `--fallback false`) or 2 (prepare), one run for contribute and prepare at 2^18. Every
prepared ptau and every setup key was byte-identical between cpu and cuda, and the CUDA
contributions passed `powersoftau verify` (2^12 and 2^16) and `zkey verify r1cs`.

## Summary

- **The backend it names was the faster one for every command at 2^16.** Where it is unsure
  (`likely`, `either`) the real gap was small or depended on the circuit.
- **Phase 1 it predicts well**: BLS12-381 contribute 6.9 s and 1.3 s against 6.8 and 1.4 real,
  prepare 77 s and 27 s against 65 and 24. BN254 prepare is better on CUDA than it says, 6.5x
  against 3.7x to 6.1x.
- **`zkey contribute` on BLS12-381 is oversold**: 4.1x to 6.7x claimed at 2^16, 3.0x real on
  sha256. The side is right, and 2^18 gets 4.6x.
- **Setup and proving depend on the circuit, as its own note says.** Its circuit is a
  join-split's shape; keccak256 and sha256 have nearly all coefficients and witness values 0 or
  1, which favours the CPU. "cuda from about 2^15" for BLS12-381 setup is wrong for keccak256 at
  2^18 (CPU 1.3x faster), and "cuda from about 2^18" for a BN254 proof is wrong for keccak256
  (CPU 1.2x faster) and a tie on railgun-13x01.
- **The first run on a new box takes 8 min 38 s, not a minute or two**: 448 s is the
  BN254 `prepare` engine opening for the first time, its kernels compiling on one core, and the
  progress line sits at 0% throughout. The proving kernels were already cached here, so a clean
  box pays more. After that the default took 56 s and `--seconds 1` 104 s.
- `--seconds 1` changed no suggestion except BN254 setup, `likely cpu` to `either`.

## Suggested against real at 2^16

A speedup is CUDA over the CPU, under 1 where the CPU wins. `speed`'s is the range over the
second default run and `--seconds 1`. Real phase 2 and proof runs are sha256 (domain 2^16).

| command | curve | speed says | cpu ms | cuda ms | real |
|---|---|---|---:|---:|---:|
| `powersoftau contribute` | BN254 | cpu, the only one | 3,639 | | |
| | BLS12-381 | cuda 4.3x to 6.7x | 6,838 | 1,427 | 4.79x |
| `powersoftau prepare phase2` | BN254 | cuda 3.7x to 6.1x | 38,423 | 5,869 | 6.55x |
| | BLS12-381 | cuda 2.3x to 3.6x | 65,304 | 23,535 | 2.77x |
| `groth16 setup` | BN254 | likely cpu, or either | 1,076 | 1,439 | 0.75x |
| | BLS12-381 | likely cuda | 2,081 | 1,799 | 1.16x |
| `zkey contribute` | BN254 | cpu, the only one | 1,088 | | |
| | BLS12-381 | cuda 4.1x to 6.7x | 2,163 | 710 | 3.05x |
| `groth16 prove` | BN254 | cpu 1.7x | 121 | 410 | 0.30x |
| | BLS12-381 | either | 237 | 432 | 0.55x |

BN254 has no CUDA key scale, so `contribute --backend cuda` stops with an error that says so.

## Either side of it

The size `speed` has CUDA winning from, then the real speedups. Setup, zkey contribute and prove
are railgun-01x01 at 2^15 and keccak256 at 2^18.

| command | curve | cuda from | 2^12 | 2^15 | 2^18 |
|---|---|---|---:|---:|---:|
| `powersoftau contribute` | BLS12-381 | 2^12 | 1.24x | | 5.93x |
| `powersoftau prepare phase2` | BN254 | 2^12 | 1.45x | | 7.55x |
| | BLS12-381 | 2^10 | 1.13x | | 3.04x |
| `groth16 setup` | BN254 | never | | 0.42x | 0.76x |
| | BLS12-381 | 2^15 | | 0.63x | 0.77x |
| `zkey contribute` | BLS12-381 | 2^14 | | 1.94x | 4.61x |
| `groth16 prove` | BN254 | 2^18 | | 0.31x | 0.81x |
| | BLS12-381 | 2^17 | | 0.55x | 1.21x |

For a key already loaded `speed` says CUDA 7.8x on BN254 and 4.6x to 4.8x on BLS12-381 at 2^16;
the [machine records](machines) have sha256 at 7.2x and 6.5x.

## Also run on the box

**A proof near 2M constraints, BLS12-381.** circomlib's SHA-256 over 34,232 bits at `--O2`:
2,031,373 constraints, 2,044,702 wires, domain 2^21, a 1.5 GB key from the local ptau. Median ms
of 5; snarkjs accepted a CUDA and a CPU proof.

| | cuda | cpu | rapidsnark v0.1.0 |
|---|---:|---:|---:|
| warm | 554.2 | 4,359.8 | 5,495.5 |
| cold, one process a proof | 3,621.8 | 5,868.5 | 5,574.9 |

**snarkjs 0.8.1 warm, BLS12-381.** One node 22.12.0 process, the key and witness read once and
given to `groth16.prove` as byte arrays, the curve's wasm and its workers kept between proofs,
one untimed proof first, every proof verified. It still parses the key's sections each time: its
API takes nothing already parsed. Cold is the machine record's.

| circuit | warm ms | proofs | cold ms |
|---|---:|---:|---:|
| `sha256` | 2,338.0 | 5 | 2,905.5 |
| `keccak256` | 7,238.5 | 5 | 8,010.9 |
| `anon-aadhaar` | 58,590.0 | 3 | 59,922.6 |

**Progress lines.** `prepare phase2 --backend cuda` prints them on a file and on a terminal, with
nothing on stdout and nothing at all under `SNARKRS_NO_PROGRESS`; `progress_cli` passes, 3 of 3.
It took 307 s: its beacons' 2^27 SHA-256 rounds, 4 s on an M2 Max, are far slower on this Xeon.
