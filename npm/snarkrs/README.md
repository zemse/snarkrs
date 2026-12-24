# @snarkrs/native

Groth16 on BN254 and BLS12-381, byte-compatible with snarkjs, from Rust: the CPU, Metal on
macOS and CUDA on Linux and Windows. This package is the `snarkrs` command line and a Node API
for warm proving, through a native addon npm picks per platform (`@snarkrs/<platform>`).

```sh
npm install @snarkrs/native
npx snarkrs groth16 prove circuit.zkey witness.wtns proof.json public.json   # as snarkjs
```

```js
const { Prover } = require('@snarkrs/native')

const prover = await Prover.load('circuit.zkey', { backend: 'metal' }) // parse and upload once
const { proof, publicSignals } = await prover.prove('witness.wtns')     // or a Buffer
prover.verify(vkey, publicSignals, proof) // true
```

Prebuilt for macOS arm64, Linux x64 and arm64 (glibc 2.35+) and Windows x64; the x64 builds
need a CPU with ADX and BMI2. Benchmarks, the other commands and the Rust library are in the
[repository](https://github.com/zemse/snarkrs).
