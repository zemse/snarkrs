# examples

Each one loads the proving key once and then proves several times (warm), on the multiplier
circuit in [`fixtures/multiplier`](fixtures/multiplier) (`out = a * b * c`, with `a` and `b`
public). The fixture's key comes from a local ceremony, fine for trying things, not for
production.

| example | package | run |
| --- | --- | --- |
| [`web`](web) | `@snarkrs/web` (browser, WebGPU) | `cd web && npm install && npm start`, then open http://localhost:8080/web/ |
| [`rust`](rust) | `snarkrs-lib` (CPU, Metal, CUDA) | `cd rust && cargo run --release` (`--features metal` or `cuda` for the GPU) |
| [`node`](node) | `@snarkrs/native` (Node, CPU, Metal, CUDA) | `cd node && npm install && npm start` (`npm start -- metal` for the GPU), and `npm run cli` for the `snarkrs` command |

Every proof is in snarkjs' format, so `snarkjs groth16 verify fixtures/multiplier/verification_key.json public.json proof.json` checks it.
