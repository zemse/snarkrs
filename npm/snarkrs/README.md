# @snarkrs/native

Groth16 on BN254 and BLS12-381, byte-compatible with snarkjs, from Rust: the CPU, Metal on
macOS and CUDA on Linux and Windows. This package is snarkjs' API for Groth16,
warm proving, and the `snarkrs` command line, through a native addon npm picks per platform
(`@snarkrs/<platform>`).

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

## snarkjs' API

`groth16`, `zKey`, `powersOfTau`, `r1cs`, `wtns` and `curves` have snarkjs 0.8.1's function names,
argument order and return values, so a script changes its import:

```js
const { powersOfTau, zKey, groth16 } = require('@snarkrs/native')

// Phase 1, for circuits of fewer than 2^12 constraints.
await powersOfTau.newAccumulator('bn128', 12, 'pot_0.ptau')
await powersOfTau.contribute('pot_0.ptau', 'pot_1.ptau', 'Alice', 'some random text')
await powersOfTau.beacon('pot_1.ptau', 'pot_2.ptau', 'beacon', '0102030405060708', 10)
await powersOfTau.preparePhase2('pot_2.ptau', 'pot.ptau', console, {
  onProgress: ({ phase, done, total }) => {},
})

// Phase 2, for one circuit.
await zKey.newZKey('circuit.r1cs', 'pot.ptau', 'circuit_0.zkey') // or groth16.setup
await zKey.contribute('circuit_0.zkey', 'circuit.zkey', 'Bob', 'more random text')
await zKey.verifyFromR1cs('circuit.r1cs', 'pot.ptau', 'circuit.zkey', console) // true

const vkey = await zKey.exportVerificationKey('circuit.zkey')
const { proof, publicSignals } = await groth16.fullProve({ a: 3, b: 5 }, 'circuit.wasm', 'circuit.zkey')
await groth16.verify(vkey, publicSignals, proof) // true
```

Every call works off the JS thread and prints nothing. After snarkjs' own arguments comes an
options object: `backend` (`auto` by default), `onProgress`, and what the command line's flags
offer. [`index.d.ts`](index.d.ts) documents each one and every difference from snarkjs:

- Files are paths or `file:` URLs. The zkey and the wasm or .wtns of a proof, and what
  `r1cs.*`, `wtns.calculate`, `wtns.exportJson` and `powersOfTau.exportJson` read, may be bytes
  or `{type: 'mem'}` too. A ceremony step refuses files in memory with a `TypeError`.
- Entropy left out is the system's randomness alone, never a prompt.
- Arguments snarkjs answers with `false` or `-1` reject with an `Error`; `false` is a verdict.
- `exportSolidityVerifier` ignores snarkjs' templates: the contract is snarkrs' own.
- `r1cs.print` takes the .r1cs and .sym files, not parsed objects.
- No PLONK or FFLONK.

`fileInfo(path)` describes any of the four binary files, and `runCli(argv)` is the command line.

Prebuilt for macOS arm64, Linux x64 and arm64 (glibc 2.35+) and Windows x64; the x64 builds
need a CPU with ADX and BMI2. Benchmarks, the other commands and the Rust library are in the
[repository](https://github.com/zemse/snarkrs).
