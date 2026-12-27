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

A whole ceremony without a file:

```js
const [ptau, pot, zkey] = [{ type: 'mem' }, { type: 'mem' }, { type: 'mem' }]
await powersOfTau.newAccumulator('bn128', 12, ptau)
await powersOfTau.contribute(ptau, ptau, 'Alice')
await powersOfTau.preparePhase2(ptau, pot)
await zKey.newZKey(r1csBytes, pot, zkey)
await zKey.contribute(zkey, zkey, 'Bob')
zkey.data // a Uint8Array
```

Every call works off the JS thread and prints nothing. After snarkjs' own arguments comes an
options object: `backend` (`auto` by default), `onProgress`, and what the command line's flags
offer. [`index.d.ts`](index.d.ts) documents each one and every difference from snarkjs:

- Files are paths, `file:` URLs or memory, as in snarkjs: bytes or `{type: 'mem', data}` to
  read, and `{type: 'mem'}` to write, whose `data` is set when the promise resolves. A path is
  faster and holds less. A step in memory writes no scratch file unless it is given `spillDir`,
  `powersOfTau.truncate` writes only to paths, and there is no `bigMem`.
- `exportJson` takes `{ out: 'file.json' }`, to write a JSON longer than the 512 MB a string holds.
- Entropy left out is the system's randomness alone, never a prompt.
- `powersOfTau.contributionState` and `zKey.contributionState` say what a contribution builds on,
  and `{ expect: hash }` refuses a file at any other state. The key is in locked memory;
  `{ secretMemory: 'locked-or-no-swap' }` rejects when it cannot be, as the command line does.
- Arguments snarkjs answers with `false` or `-1` reject with an `Error`; `false` is a verdict.
- `exportSolidityVerifier` ignores snarkjs' templates: the contract is snarkrs' own.
- `r1cs.print` takes the .r1cs and .sym files, not parsed objects.
- No PLONK or FFLONK.

`fileInfo(file)` describes any of the four binary files, and `runCli(argv)` is the command line.

Prebuilt for macOS arm64, Linux x64 and arm64 (glibc 2.35+) and Windows x64; the x64 builds
need a CPU with ADX and BMI2. Benchmarks, the other commands and the Rust library are in the
[repository](https://github.com/zemse/snarkrs).
